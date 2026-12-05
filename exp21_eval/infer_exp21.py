"""Self-contained batched GPU overlap-add + L/R swap TTA inference engine for Exp21."""
import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

EXP21_EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21_EVAL_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_EVAL_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_exp20 import SeparatorExp20

DEFAULT_CHECKPOINT_PATH = EXP21_DIR / "runs" / "exp21_seed909" / "best_ema.pt"
DEFAULT_CONFIG_PATH = EXP21_DIR / "config_exp21.json"
EXPECTED_MODEL_PARAMETERS = 11_662_596
SAMPLE_RATE = 44100
DEFAULT_CHUNK_SAMPLES = 176400
BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
INFERENCE_MODES: tuple[str, ...] = ("baseline", "dense", "dense_lr_tta")

MODE_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {"overlap_ratio": 0.5, "lr_tta": False},
    "dense": {"overlap_ratio": 0.75, "lr_tta": False},
    "dense_lr_tta": {"overlap_ratio": 0.75, "lr_tta": True},
}


def load_validation_defaults(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read validation chunk/precision defaults from config_exp21.json when available."""
    path = Path(config_path)
    if not path.is_file():
        return {
            "segment_frames": DEFAULT_CHUNK_SAMPLES,
            "hop_frames": DEFAULT_CHUNK_SAMPLES // 2,
            "sample_rate": SAMPLE_RATE,
            "precision": "fp32",
        }
    cfg = json.loads(path.read_text(encoding="utf-8"))
    val = cfg.get("validation", {})
    return {
        "segment_frames": int(val.get("segment_frames", DEFAULT_CHUNK_SAMPLES)),
        "hop_frames": int(val.get("hop_frames", DEFAULT_CHUNK_SAMPLES // 2)),
        "sample_rate": int(val.get("sample_rate", SAMPLE_RATE)),
        "precision": str(val.get("precision", "FP32")).lower(),
    }


def extract_state_dict(ckpt: dict[str, Any], arm: str = "ema") -> tuple[dict[str, torch.Tensor], str]:
    """Inspect a checkpoint dictionary and extract EMA or raw model weights."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(ckpt).__name__}")
    arm_norm = arm.lower().strip()
    if arm_norm not in ("ema", "raw"):
        raise ValueError(f"Unsupported checkpoint arm {arm!r}; expected 'ema' or 'raw'")

    if arm_norm == "ema":
        if ckpt.get("weights_type") == "ema" and isinstance(ckpt.get("weights"), dict):
            return ckpt["weights"], "weights(ema)"
        if isinstance(ckpt.get("ema"), dict) and isinstance(ckpt["ema"].get("weights"), dict):
            return ckpt["ema"]["weights"], "ema.weights"
        if isinstance(ckpt.get("weights"), dict) and ckpt.get("weights_type") != "raw":
            return ckpt["weights"], "weights"
        if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt, "raw_state_dict"
        raise ValueError(
            f"Could not locate EMA state dict in checkpoint with keys {sorted(ckpt.keys())}"
        )

    if isinstance(ckpt.get("raw_model"), dict):
        return ckpt["raw_model"], "raw_model"
    if ckpt.get("weights_type") == "raw" and isinstance(ckpt.get("weights"), dict):
        return ckpt["weights"], "weights(raw)"
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, "raw_state_dict"
    raise ValueError(
        f"Checkpoint does not contain raw model weights (weights_type={ckpt.get('weights_type')!r}, "
        f"keys={sorted(ckpt.keys())}); use latest.pt or milestone_step_*.pt for --arm raw"
    )


def load_separator_exp21(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    *,
    arm: str = "ema",
    device: torch.device | str = "cuda",
    expected_params: int = EXPECTED_MODEL_PARAMETERS,
) -> tuple[SeparatorExp20, dict[str, Any]]:
    """Instantiate SeparatorExp20, load EMA/raw weights from checkpoint, and set eval mode."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict, state_source = extract_state_dict(ckpt, arm=arm)

    model = SeparatorExp20(checkpoint_blocks=False)
    n_params = sum(p.numel() for p in model.parameters())
    if expected_params is not None and n_params != int(expected_params):
        raise RuntimeError(f"Parameter count mismatch: {n_params} != {expected_params}")

    model.load_state_dict(state_dict, strict=True)
    target_device = torch.device(device)
    model = model.to(target_device).eval().requires_grad_(False)

    meta = {
        "checkpoint_path": str(ckpt_path),
        "step": ckpt.get("step"),
        "arm": arm.lower().strip(),
        "state_source": state_source,
        "identity": ckpt.get("identity"),
        "n_parameters": int(n_params),
        "artist_macro": ckpt.get("artist_macro"),
    }
    return model, meta


def compute_chunk_starts(
    total_samples: int,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    overlap_ratio: float = 0.5,
) -> list[int]:
    """Compute chunk start offsets covering [0, total_samples) with exact trailing coverage."""
    if min(total_samples, chunk_samples) <= 0 or not 0.0 <= overlap_ratio < 0.95:
        raise ValueError("Positive lengths and overlap_ratio in [0, 0.95) are required")
    if total_samples <= chunk_samples:
        return [0]
    last = total_samples - chunk_samples
    hop = max(1, round(chunk_samples * (1.0 - overlap_ratio)))
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)
    return starts


def positive_hann_window(chunk_samples: int) -> np.ndarray:
    """Strictly positive raised-cosine Hann window matching Exp10/Exp21 OverlapAdd."""
    return np.hanning(chunk_samples + 2)[1:-1].astype(np.float32)


def _infer_single_pass(
    model: torch.nn.Module,
    mix_f32: np.ndarray,
    *,
    device: torch.device,
    chunk_samples: int,
    overlap_ratio: float,
    batch_size: int,
    precision: str,
    mixture_consistency: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run batched overlap-add chunked inference on a (2, T) float32 stereo array."""
    if mix_f32.ndim != 2 or mix_f32.shape[0] != 2 or mix_f32.shape[1] <= 0:
        raise ValueError(f"Expected stereo waveform (2, T) with T > 0, got {mix_f32.shape}")
    if not np.isfinite(mix_f32).all():
        raise ValueError("Mixture waveform contains non-finite values")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    prec = precision.lower().strip()
    if prec not in ("fp32", "bf16"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32' or 'bf16'")

    total_samples = int(mix_f32.shape[1])
    starts = compute_chunk_starts(total_samples, chunk_samples, overlap_ratio)
    window = (
        positive_hann_window(chunk_samples)
        if len(starts) > 1
        else np.ones(chunk_samples, dtype=np.float32)
    )

    if total_samples < chunk_samples:
        padded = np.pad(mix_f32, ((0, 0), (0, chunk_samples - total_samples)))
    else:
        padded = mix_f32

    v_acc = np.zeros((2, total_samples), dtype=np.float32)
    i_acc = None if mixture_consistency else np.zeros((2, total_samples), dtype=np.float32)
    w_acc = np.zeros(total_samples, dtype=np.float32)

    use_bf16 = prec == "bf16" and device.type == "cuda"
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if use_bf16
        else torch.autocast(device.type, enabled=False)
    )

    with torch.inference_mode(), sdpa_kernel(BACKENDS), autocast_ctx:
        for idx in range(0, len(starts), batch_size):
            batch_starts = starts[idx : idx + batch_size]
            batch_np = np.stack(
                [padded[:, s : s + chunk_samples] for s in batch_starts],
                axis=0,
            )
            batch_tensor = torch.from_numpy(batch_np).to(device=device, dtype=torch.float32)
            out = model(batch_tensor)
            pred_v_np = out[0].float().cpu().numpy()
            pred_i_np = None if mixture_consistency else out[1].float().cpu().numpy()

            for b_i, start in enumerate(batch_starts):
                length = min(chunk_samples, total_samples - start)
                end = start + length
                w_slice = window[:length]
                v_acc[:, start:end] += pred_v_np[b_i, :, :length] * w_slice
                if i_acc is not None and pred_i_np is not None:
                    i_acc[:, start:end] += pred_i_np[b_i, :, :length] * w_slice
                w_acc[start:end] += w_slice

    if np.any(w_acc <= 0):
        raise RuntimeError("Overlap-add weights failed to cover full waveform")

    pred_v = (v_acc / w_acc).astype(np.float32, copy=False)
    if mixture_consistency:
        pred_i = (mix_f32 - pred_v).astype(np.float32, copy=False)
    else:
        assert i_acc is not None
        pred_i = (i_acc / w_acc).astype(np.float32, copy=False)

    return pred_v, pred_i, len(starts)


def separate_waveform(
    model: torch.nn.Module,
    mixture: np.ndarray,
    *,
    mode: str = "dense_lr_tta",
    device: torch.device | str = "cuda",
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    batch_size: int = 8,
    precision: str = "fp32",
    mixture_consistency: bool = True,
) -> dict[str, Any]:
    """Separate a stereo (2, T) waveform using baseline, dense, or dense_lr_tta mode."""
    if mode not in MODE_SPECS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {INFERENCE_MODES}")
    if model.training:
        raise ValueError("Inference requires an evaluation-mode model (.eval())")

    spec = MODE_SPECS[mode]
    mix_f32 = np.ascontiguousarray(mixture, dtype=np.float32)
    target_device = torch.device(device)

    pred_v_lr, pred_i_lr, chunks_lr = _infer_single_pass(
        model,
        mix_f32,
        device=target_device,
        chunk_samples=chunk_samples,
        overlap_ratio=float(spec["overlap_ratio"]),
        batch_size=batch_size,
        precision=precision,
        mixture_consistency=mixture_consistency,
    )

    total_chunks = chunks_lr
    if spec["lr_tta"]:
        mix_rl = np.ascontiguousarray(mix_f32[::-1, :])
        pred_v_rl, pred_i_rl, chunks_rl = _infer_single_pass(
            model,
            mix_rl,
            device=target_device,
            chunk_samples=chunk_samples,
            overlap_ratio=float(spec["overlap_ratio"]),
            batch_size=batch_size,
            precision=precision,
            mixture_consistency=mixture_consistency,
        )
        total_chunks += chunks_rl
        pred_v = (
            0.5 * (pred_v_lr.astype(np.float64) + pred_v_rl[::-1, :].astype(np.float64))
        ).astype(np.float32)
        if mixture_consistency:
            pred_i = (mix_f32 - pred_v).astype(np.float32)
        else:
            pred_i = (
                0.5 * (pred_i_lr.astype(np.float64) + pred_i_rl[::-1, :].astype(np.float64))
            ).astype(np.float32)
    else:
        pred_v = pred_v_lr
        pred_i = pred_i_lr

    mixture_residual = float(np.max(np.abs(pred_v + pred_i - mix_f32)))
    if mixture_consistency:
        tol = 2e-5 * max(1.0, float(np.max(np.abs(mix_f32))))
        if mixture_residual > tol:
            raise RuntimeError(f"Mixture consistency violated: residual={mixture_residual:.3e} > {tol:.3e}")

    return {
        "vocals": pred_v,
        "instrumental": pred_i,
        "chunks": int(total_chunks),
        "mode": mode,
        "precision": precision.lower().strip(),
        "mixture_max_abs": mixture_residual,
    }


def read_audio_stereo_44k(
    input_path: Path | str,
    target_sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read local audio file via soundfile, converting mono->stereo and resampling to 44.1 kHz."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {path}")

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    orig_frames, orig_channels = audio.shape
    was_mono = False
    if orig_channels == 1:
        audio = np.repeat(audio, 2, axis=1)
        was_mono = True
        print(
            f"[warn] Input {path.name} is mono (1ch); duplicated channel to stereo.",
            file=sys.stderr,
        )
    elif orig_channels != 2:
        raise ValueError(f"Expected mono or stereo audio, got {orig_channels} channels in {path}")

    wave = np.ascontiguousarray(audio.T, dtype=np.float32)
    resampled = False
    if int(sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(sr))
        up = int(target_sr) // g
        down = int(sr) // g
        print(
            f"[warn] Input {path.name} sample rate is {sr} Hz (expected {target_sr} Hz); "
            f"resampling via resample_poly(up={up}, down={down}).",
            file=sys.stderr,
        )
        wave = np.ascontiguousarray(
            resample_poly(wave, up, down, axis=-1).astype(np.float32)
        )
        resampled = True

    info = {
        "input_path": str(path),
        "orig_sample_rate": int(sr),
        "orig_channels": int(orig_channels),
        "orig_frames": int(orig_frames),
        "sample_rate": int(target_sr),
        "frames": int(wave.shape[1]),
        "duration_sec": float(wave.shape[1] / target_sr),
        "was_mono": was_mono,
        "resampled": resampled,
    }
    return wave, info


def _peak_dbfs(peak_linear: float) -> float:
    return float(20.0 * math.log10(max(peak_linear, 1e-12)))


def separate_audio_file(
    input_path: Path | str,
    out_dir: Path | str,
    *,
    model: torch.nn.Module | None = None,
    model_meta: dict[str, Any] | None = None,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    mode: str = "dense_lr_tta",
    batch_size: int = 8,
    precision: str = "fp32",
    subtype: str = "PCM_24",
    mixture_consistency: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Separate a local audio file into out_dir/vocals.wav and out_dir/instrumental.wav."""
    subtype_norm = subtype.upper().strip()
    if subtype_norm not in ("PCM_24", "FLOAT"):
        raise ValueError(f"Unsupported WAV subtype {subtype!r}; expected 'PCM_24' or 'FLOAT'")

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if model is None:
        model, model_meta = load_separator_exp21(
            checkpoint_path=checkpoint_path,
            arm=arm,
            device=target_device,
        )

    mixture, audio_info = read_audio_stereo_44k(input_path, target_sr=SAMPLE_RATE)

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    t0 = perf_counter()
    res = separate_waveform(
        model,
        mixture,
        mode=mode,
        device=target_device,
        chunk_samples=DEFAULT_CHUNK_SAMPLES,
        batch_size=batch_size,
        precision=precision,
        mixture_consistency=mixture_consistency,
    )
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed_sec = perf_counter() - t0

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vocals_path = out_path / "vocals.wav"
    inst_path = out_path / "instrumental.wav"

    vocals = res["vocals"]
    inst = res["instrumental"]
    peak_mix = float(np.max(np.abs(mixture)))
    peak_v = float(np.max(np.abs(vocals)))
    peak_i = float(np.max(np.abs(inst)))

    if subtype_norm == "PCM_24" and max(peak_v, peak_i) >= 1.0:
        print(
            f"[warn] Output peak >= 1.0 (vocals={peak_v:.4f}, instrumental={peak_i:.4f}) "
            "may clip in PCM_24; re-run with --subtype FLOAT to preserve headroom.",
            file=sys.stderr,
        )

    sf.write(str(vocals_path), vocals.T, SAMPLE_RATE, subtype=subtype_norm)
    sf.write(str(inst_path), inst.T, SAMPLE_RATE, subtype=subtype_norm)

    rtf = elapsed_sec / max(audio_info["duration_sec"], 1e-9)
    step_str = model_meta.get("step") if model_meta else "custom"
    arm_str = model_meta.get("arm") if model_meta else arm
    print(
        f"[exp21_eval] Separated {Path(input_path).name} ({audio_info['duration_sec']:.2f}s @ {SAMPLE_RATE} Hz)\n"
        f"  mode={mode} precision={precision} batch_size={batch_size} arm={arm_str} step={step_str} chunks={res['chunks']}\n"
        f"  runtime={elapsed_sec:.2f}s (RTF={rtf:.4f}x)\n"
        f"  peaks: mixture={peak_mix:.4f} ({_peak_dbfs(peak_mix):.2f} dBFS), "
        f"vocals={peak_v:.4f} ({_peak_dbfs(peak_v):.2f} dBFS), "
        f"instrumental={peak_i:.4f} ({_peak_dbfs(peak_i):.2f} dBFS)\n"
        f"  wrote: {vocals_path}\n"
        f"  wrote: {inst_path}",
        flush=True,
    )

    return {
        **audio_info,
        "vocals_path": str(vocals_path),
        "instrumental_path": str(inst_path),
        "mode": mode,
        "precision": precision,
        "subtype": subtype_norm,
        "chunks": res["chunks"],
        "runtime_sec": float(elapsed_sec),
        "rtf": float(rtf),
        "peak_mixture": peak_mix,
        "peak_vocals": peak_v,
        "peak_instrumental": peak_i,
        "mixture_max_abs": res["mixture_max_abs"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exp21 overlap-add + L/R swap TTA audio separation CLI."
    )
    parser.add_argument(
        "--separate-file",
        required=True,
        type=Path,
        help="Input audio file path (WAV/FLAC).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory where vocals.wav and instrumental.wav will be written.",
    )
    parser.add_argument(
        "--mode",
        choices=INFERENCE_MODES,
        default="dense_lr_tta",
        help="Inference mode (default: dense_lr_tta).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"Checkpoint path (default: {DEFAULT_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--arm",
        choices=("ema", "raw"),
        default="ema",
        help="Checkpoint weights arm to load (default: ema).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Chunk batch size for GPU inference (default: 8).",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="fp32",
        help="Inference precision (default: fp32, matching Exp21 validation).",
    )
    parser.add_argument(
        "--subtype",
        choices=("PCM_24", "FLOAT"),
        default="PCM_24",
        help="Output WAV encoding subtype (default: PCM_24).",
    )
    parser.add_argument(
        "--no-mixture-consistency",
        action="store_true",
        help="Use raw model instrumental output instead of mixture - vocals.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device override (e.g. 'cuda' or 'cpu').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    separate_audio_file(
        args.separate_file,
        args.out_dir,
        checkpoint_path=args.checkpoint,
        arm=args.arm,
        mode=args.mode,
        batch_size=args.batch_size,
        precision=args.precision,
        subtype=args.subtype,
        mixture_consistency=not args.no_mixture_consistency,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
