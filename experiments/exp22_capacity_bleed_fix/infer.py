"""CLI and Python API for stereo vocal/instrumental separation using SeparatorExp22."""
import sys

sys.dont_write_bytecode = True

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

EXP22_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP22_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from chunking import OverlapAdd, chunk_starts
from model_exp22 import EXPECTED_PARAMETERS, SeparatorExp22
from scratch_model import N_FFT, RATE, SEGMENT

DEFAULT_CHECKPOINT = EXP22_DIR / "runs" / "exp22_seed909" / "best_ema.pt"
FALLBACK_FP16_CHECKPOINT = EXP22_DIR / "runs" / "exp22_seed909" / "best_ema_fp16.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "exp22_infer"
AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"})


def resolve_checkpoint_path(checkpoint_path: Path | str | None = None) -> Path:
    """Resolve checkpoint path, automatically falling back from best_ema.pt to best_ema_fp16.pt."""
    requested = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
    if requested.is_file():
        return requested

    candidates: list[Path] = []
    if requested.name == "best_ema.pt":
        candidates.append(requested.with_name("best_ema_fp16.pt"))
        if requested.resolve() == DEFAULT_CHECKPOINT.resolve():
            candidates.append(FALLBACK_FP16_CHECKPOINT)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = ", ".join(str(p) for p in [requested, *candidates])
    raise FileNotFoundError(f"Checkpoint not found (tried: {tried})")


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve target torch.device, auto-detecting CUDA when device is None or 'auto'."""
    if device is None or (isinstance(device, str) and device.strip().lower() in ("", "auto")):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def extract_weights(ckpt: Any) -> dict[str, torch.Tensor]:
    """Extract a model state dict from an Exp22 checkpoint (fp32 or fp16) or raw tensor dict."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(ckpt).__name__}")
    if isinstance(ckpt.get("weights"), dict):
        return ckpt["weights"]
    if isinstance(ckpt.get("ema"), dict) and isinstance(ckpt["ema"].get("weights"), dict):
        return ckpt["ema"]["weights"]
    if isinstance(ckpt.get("raw_model"), dict):
        return ckpt["raw_model"]
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise ValueError(f"Could not locate model weights in checkpoint with keys {sorted(ckpt.keys())}")


def load_model_exp22(
    checkpoint_path: Path | str | None = None,
    device: str | torch.device | None = None,
) -> tuple[SeparatorExp22, dict[str, Any], torch.device]:
    """Load SeparatorExp22 in float32 eval mode from either an fp32 or fp16 checkpoint."""
    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)
    target_device = resolve_device(device)

    ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
    raw_state = extract_weights(ckpt)

    storage_dtypes = sorted({str(t.dtype) for t in raw_state.values() if isinstance(t, torch.Tensor)})
    fp32_state = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in raw_state.items()
    }

    model = SeparatorExp22(checkpoint_blocks=False).float()
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != EXPECTED_PARAMETERS:
        raise RuntimeError(f"Parameter count mismatch: {n_params} != {EXPECTED_PARAMETERS}")

    model.load_state_dict(fp32_state, strict=True)
    model = model.float().to(target_device).eval().requires_grad_(False)

    meta = {
        "checkpoint_path": str(resolved_ckpt),
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "storage_dtypes": storage_dtypes,
        "n_parameters": int(n_params),
        "device": str(target_device),
    }
    return model, meta, target_device


def read_audio_file(
    input_path: Path | str,
    target_sr: int = RATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read audio via Path.open('rb') for non-ASCII path safety and resample to target_sr."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {path}")

    with path.open("rb") as fh:
        audio, sr = sf.read(fh, dtype="float32", always_2d=True)

    orig_frames, orig_channels = audio.shape
    if orig_channels == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif orig_channels != 2:
        raise ValueError(f"Expected mono or stereo audio, got {orig_channels} channels in {path}")

    wave = np.ascontiguousarray(audio.T, dtype=np.float32)
    resampled = False
    if int(sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(sr))
        wave = np.ascontiguousarray(
            resample_poly(wave, int(target_sr) // g, int(sr) // g, axis=-1).astype(np.float32)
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
        "resampled": resampled,
    }
    return wave, info


def write_wav_file(
    output_path: Path | str,
    wave_2t: np.ndarray,
    sample_rate: int = RATE,
    subtype: str = "PCM_24",
) -> None:
    """Write a (2, T) float32 waveform to a WAV file via Path.open('wb')."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        sf.write(fh, wave_2t.T, sample_rate, format="WAV", subtype=subtype)


def separate_waveform_exp22(
    model: SeparatorExp22,
    mixture_2t: np.ndarray,
    *,
    overlap: float = 0.5,
    device: str | torch.device | None = None,
    chunk_samples: int = SEGMENT,
    batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate a stereo (2, T) waveform using SeparatorExp22 and OverlapAdd."""
    if mixture_2t.ndim != 2 or mixture_2t.shape[0] != 2 or mixture_2t.shape[1] <= 0:
        raise ValueError(f"Expected stereo waveform (2, T) with T > 0, got {mixture_2t.shape}")
    if not 0.0 <= overlap < 0.95:
        raise ValueError(f"overlap must be in [0.0, 0.95), got {overlap}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if chunk_samples <= N_FFT // 2:
        raise ValueError(f"chunk_samples must be > {N_FFT // 2}, got {chunk_samples}")

    target_device = resolve_device(device) if device is not None else next(model.parameters()).device
    model.float().eval()

    mix_f32 = np.ascontiguousarray(mixture_2t, dtype=np.float32)
    total_samples = int(mix_f32.shape[1])
    starts = chunk_starts(total_samples, chunk_samples, overlap)
    padded = (
        np.pad(mix_f32, ((0, 0), (0, chunk_samples - total_samples)))
        if total_samples < chunk_samples
        else mix_f32
    )

    accumulator = OverlapAdd(2, total_samples, chunk_samples, windowed=len(starts) > 1)
    with torch.inference_mode(), torch.autocast(target_device.type, enabled=False):
        for idx in range(0, len(starts), batch_size):
            batch_starts = starts[idx : idx + batch_size]
            batch_np = np.stack([padded[:, s : s + chunk_samples] for s in batch_starts], axis=0)
            batch_tensor = torch.from_numpy(batch_np).to(device=target_device, dtype=torch.float32)
            pred_v, _ = model(batch_tensor)
            pred_v_np = pred_v.float().cpu().numpy()
            for b_i, start in enumerate(batch_starts):
                accumulator.add(pred_v_np[b_i], start)

    vocals = accumulator.finish().astype(np.float32, copy=False)
    instrumental = (mix_f32 - vocals).astype(np.float32, copy=False)
    return vocals, instrumental


def _collect_input_files(input_path: Path) -> tuple[list[Path], bool]:
    if input_path.is_file():
        return [input_path], False
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"No audio files found in directory: {input_path}")
        return files, True
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def run_inference(
    input_path: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    checkpoint_path: Path | str | None = None,
    overlap: float = 0.5,
    device: str | torch.device | None = None,
    chunk_samples: int = SEGMENT,
    batch_size: int = 4,
    subtype: str = "PCM_24",
) -> list[dict[str, Any]]:
    """Run Exp22 vocal/instrumental separation on an audio file or directory of audio files."""
    in_path = Path(input_path)
    out_root = Path(output_dir)
    files, is_dir = _collect_input_files(in_path)
    model, meta, target_device = load_model_exp22(checkpoint_path=checkpoint_path, device=device)

    results: list[dict[str, Any]] = []
    for audio_file in files:
        mix_2t, info = read_audio_file(audio_file, target_sr=RATE)
        vocals, instrumental = separate_waveform_exp22(
            model,
            mix_2t,
            overlap=overlap,
            device=target_device,
            chunk_samples=chunk_samples,
            batch_size=batch_size,
        )
        track_out_dir = (out_root / audio_file.stem) if is_dir else out_root
        vocals_path = track_out_dir / "vocals.wav"
        inst_path = track_out_dir / "instrumental.wav"
        write_wav_file(vocals_path, vocals, sample_rate=RATE, subtype=subtype)
        write_wav_file(inst_path, instrumental, sample_rate=RATE, subtype=subtype)

        print(
            f"[exp22] {audio_file.name} ({info['duration_sec']:.2f}s) -> "
            f"{vocals_path}, {inst_path} (device={target_device}, overlap={overlap})",
            flush=True,
        )
        results.append(
            {
                **info,
                "vocals_path": str(vocals_path),
                "instrumental_path": str(inst_path),
                "checkpoint_path": meta["checkpoint_path"],
                "step": meta["step"],
                "device": str(target_device),
            }
        )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Separate vocals and instrumental stems using SeparatorExp22."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an input audio file or a directory of audio files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=(
            f"Checkpoint path (default: {DEFAULT_CHECKPOINT}; "
            "automatically falls back to best_ema_fp16.pt if absent)."
        ),
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Overlap ratio between consecutive 4s chunks in [0.0, 0.95) (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device ('cuda' or 'cpu'; default: auto-detect).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Chunk batch size for inference (default: 4).",
    )
    parser.add_argument(
        "--subtype",
        choices=("PCM_24", "FLOAT"),
        default="PCM_24",
        help="Output WAV subtype (default: PCM_24).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_inference(
        args.input,
        args.output,
        checkpoint_path=args.checkpoint,
        overlap=args.overlap,
        device=args.device,
        batch_size=args.batch_size,
        subtype=args.subtype,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
