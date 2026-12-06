"""MUSDB18-HQ test benchmark, MoisesDB dev evaluator, and GPU smoke test for Exp22."""
import sys

sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from copy import copy
from datetime import datetime, timezone
import io
import itertools
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp
from time import perf_counter
from typing import Any, Callable
from zipfile import ZipFile, ZipInfo

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

EXP22_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP22_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_exp22 import EXPECTED_PARAMETERS, SeparatorExp22

EXPECTED_MODEL_PARAMETERS = EXPECTED_PARAMETERS
DEFAULT_CHECKPOINT_PATH = EXP22_DIR / "runs" / "exp22_seed909" / "best_ema.pt"
DEFAULT_CONFIG_PATH = EXP22_DIR / "config_exp22.json"
EXP21_MUSDB_REPORT_PATH = REPO_ROOT / "exp21_eval" / "results" / "musdb18hq_test_report.json"
RESULTS_DIR = EXP22_DIR / "results"

SAMPLE_RATE = 44100
DEFAULT_CHUNK_SAMPLES = 176400
BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
INFERENCE_MODES: tuple[str, ...] = ("baseline", "dense", "dense_lr_tta")
DEFAULT_MODES: tuple[str, ...] = ("baseline", "dense")

MODE_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {"overlap_ratio": 0.5, "lr_tta": False},
    "dense": {"overlap_ratio": 0.75, "lr_tta": False},
    "dense_lr_tta": {"overlap_ratio": 0.75, "lr_tta": True},
}

MUSDB_STEMS: tuple[str, ...] = (
    "mixture.wav",
    "vocals.wav",
    "drums.wav",
    "bass.wav",
    "other.wav",
)
MUSDB_TRAIN_OVERLAP_ARTISTS: frozenset[str] = frozenset(
    {"hollowground", "skelpolu", "thelongwait"}
)
MUSDB_METRIC_KEYS: tuple[str, ...] = (
    "vocal_sdr_db",
    "instrumental_sdr_db",
    "vocal_sdr_1s_median_db",
    "instrumental_sdr_1s_median_db",
    "v_side_sdr_db",
    "i_side_sdr_db",
    "abs_vocal_bleed_coeff",
    "signed_vocal_bleed_coeff",
    "inst_to_vocal_bleed_coeff",
)
EPS = 1e-8
GIB = 1024**3
MIB = 1024**2


class MusdbGuardError(ValueError):
    """Raised when an archive path violates the strict test/-only MUSDB18-HQ boundary."""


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


def load_separator_exp22(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    *,
    arm: str = "ema",
    device: torch.device | str = "cuda",
    expected_params: int = EXPECTED_MODEL_PARAMETERS,
) -> tuple[SeparatorExp22, dict[str, Any]]:
    """Instantiate SeparatorExp22, load EMA/raw weights from checkpoint, and set eval mode."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict, state_source = extract_state_dict(ckpt, arm=arm)

    model = SeparatorExp22(checkpoint_blocks=False)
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
    """Strictly positive raised-cosine Hann window matching Exp10/Exp22 OverlapAdd."""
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
    mode: str = "dense",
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
    mode: str = "dense",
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
        model, model_meta = load_separator_exp22(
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
        f"[exp22_eval] Separated {Path(input_path).name} ({audio_info['duration_sec']:.2f}s @ {SAMPLE_RATE} Hz)\n"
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


def assert_musdb_test_member(member_name: str) -> str:
    """Validate that an archive path strictly targets test/<song>/<file> and never train/."""
    norm = str(member_name).replace("\\", "/").lstrip("/")
    if not norm:
        raise MusdbGuardError(f"Empty archive member path rejected: {member_name!r}")
    parts = norm.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise MusdbGuardError(f"Unsafe archive member path rejected: {member_name!r}")
    lowered = norm.casefold()
    if lowered.startswith("train/") or "/train/" in lowered:
        raise MusdbGuardError(f"MUSDB18-HQ train/ access is strictly forbidden: {member_name!r}")
    if not lowered.startswith("test/"):
        raise MusdbGuardError(f"Archive member outside test/ rejected: {member_name!r}")
    return norm


def normalize_musdb_artist(song_name: str) -> str:
    """Normalize the artist prefix before ' - ' for overlap checks."""
    prefix = song_name.split(" - ", 1)[0]
    return re.sub(r"[^a-z0-9]+", "", prefix.casefold())


def is_musdb_train_overlap_song(song_name: str) -> bool:
    """Return True if the song's artist appears in MUSDB18-HQ train."""
    return normalize_musdb_artist(song_name) in MUSDB_TRAIN_OVERLAP_ARTISTS


def resolve_musdb18hq_zip(explicit_path: Path | str | None = None) -> Path:
    """Locate musdb18hq.zip from explicit argument or config_exp22.json candidates."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"MUSDB18-HQ archive not found: {path}")
        return path

    candidates: list[Path] = []
    if DEFAULT_CONFIG_PATH.is_file():
        cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        candidates.extend(Path(p) for p in cfg.get("musdb18hq_archive_candidates", []))
    if not candidates:
        candidates = [Path("D:/musdb18hq.zip"), Path("C:/Users/pasha/Downloads/musdb18hq.zip")]

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find musdb18hq.zip in candidates: {[str(c) for c in candidates]}")


class StrictMusdbTestArchive:
    """Read-only ZIP wrapper that permits access strictly to test/ entries in musdb18hq.zip."""

    def __init__(self, zip_path: Path | str):
        self.path = Path(zip_path)
        self._archive: ZipFile | None = None
        self._allowed_members: dict[str, ZipInfo] = {}
        self._songs: dict[str, dict[str, str]] = {}

    def __enter__(self) -> "StrictMusdbTestArchive":
        self._archive = ZipFile(self.path, "r")
        songs: dict[str, dict[str, str]] = defaultdict(dict)
        allowed: dict[str, ZipInfo] = {}
        for info in self._archive.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/")
            if not norm.casefold().startswith("test/"):
                continue
            assert_musdb_test_member(norm)
            parts = norm.split("/")
            if len(parts) == 3 and parts[2].lower().endswith(".wav"):
                song_name, stem_file = parts[1], parts[2]
                if stem_file in MUSDB_STEMS:
                    allowed[norm] = info
                    songs[song_name][stem_file] = norm

        complete_songs: dict[str, dict[str, str]] = {}
        for song_name in sorted(songs):
            stems = songs[song_name]
            missing = [s for s in MUSDB_STEMS if s not in stems]
            if missing:
                raise ValueError(f"MUSDB18-HQ test song {song_name!r} missing stems: {missing}")
            complete_songs[song_name] = stems

        if not complete_songs:
            raise ValueError(f"No complete test/<song>/ stem sets found in {self.path}")

        self._allowed_members = allowed
        self._songs = complete_songs
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._archive is not None:
            self._archive.close()
            self._archive = None

    def list_test_songs(self) -> list[str]:
        return sorted(self._songs.keys())

    def _validated_info(self, member_name: str | ZipInfo) -> ZipInfo:
        if isinstance(member_name, ZipInfo):
            member_name = member_name.filename
        norm = assert_musdb_test_member(member_name)
        if norm not in self._allowed_members:
            raise MusdbGuardError(f"Archive member not in allowed test/ stem set: {member_name!r}")
        return self._allowed_members[norm]

    def getinfo(self, member_name: str) -> ZipInfo:
        return copy(self._validated_info(member_name))

    def open(self, member_name: str | ZipInfo):
        if self._archive is None:
            raise RuntimeError("StrictMusdbTestArchive must be used as a context manager")
        return self._archive.open(self._validated_info(member_name), "r")

    def load_test_song(self, song_name: str) -> dict[str, np.ndarray]:
        if song_name not in self._songs:
            raise KeyError(f"Unknown MUSDB18-HQ test song: {song_name!r}")
        stems_map = self._songs[song_name]
        loaded: dict[str, np.ndarray] = {}
        expected_frames: int | None = None

        for stem_file in MUSDB_STEMS:
            member = stems_map[stem_file]
            with self.open(member) as handle:
                raw_bytes = handle.read()
            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            if int(sr) != SAMPLE_RATE:
                raise ValueError(f"Expected {SAMPLE_RATE} Hz in {member}, got {sr} Hz")
            if audio.shape[1] != 2:
                raise ValueError(f"Expected stereo (2ch) in {member}, got {audio.shape[1]}ch")
            if expected_frames is None:
                expected_frames = int(audio.shape[0])
            elif int(audio.shape[0]) != expected_frames:
                raise ValueError(
                    f"Frame mismatch in {song_name}/{stem_file}: {audio.shape[0]} != {expected_frames}"
                )
            stem_key = stem_file[:-4]
            loaded[stem_key] = np.ascontiguousarray(audio.T, dtype=np.float32)

        return loaded


def compute_global_csdr(
    target: np.ndarray,
    estimate: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Global song-level cSDR: 10 * log10(sum(target^2) / sum((target - est)^2))."""
    t = np.asarray(target, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    if t.shape != e.shape:
        raise ValueError(f"Shape mismatch in compute_global_csdr: {t.shape} != {e.shape}")
    num = float(np.sum(t * t))
    if num <= eps:
        return float("nan")
    den = float(np.sum((t - e) ** 2))
    return float(10.0 * math.log10((num + eps) / (den + eps)))


def compute_1s_median_sdr(
    target: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    min_target_energy: float = 1e-8,
    eps: float = 1e-12,
) -> tuple[float, int]:
    """Non-overlapping 1-second chunk median SDR, skipping segments with target energy < 1e-8."""
    t = np.asarray(target, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    if t.shape != e.shape or t.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays, got {t.shape} and {e.shape}")
    total_samples = int(t.shape[-1])
    seg_len = int(sample_rate)
    if seg_len <= 0:
        raise ValueError(f"Invalid sample_rate={sample_rate}")

    seg_sdrs: list[float] = []
    for start in range(0, total_samples - seg_len + 1, seg_len):
        t_seg = t[:, start : start + seg_len]
        e_seg = e[:, start : start + seg_len]
        seg_energy = float(np.sum(t_seg * t_seg))
        if seg_energy < min_target_energy:
            continue
        err_energy = float(np.sum((t_seg - e_seg) ** 2))
        seg_sdrs.append(10.0 * math.log10((seg_energy + eps) / (err_energy + eps)))

    if not seg_sdrs:
        return float("nan"), 0
    return float(np.median(np.asarray(seg_sdrs, dtype=np.float64))), len(seg_sdrs)


def compute_side_sdr_exp22(ref: np.ndarray, pred: np.ndarray) -> float | None:
    """Stereo side-channel SDR matching exp10_scratch/validation.py::side_sdr."""
    ref_side = (ref[0].astype(np.float64) - ref[1].astype(np.float64)) * 0.5
    pred_side = (pred[0].astype(np.float64) - pred[1].astype(np.float64)) * 0.5
    power = float(np.dot(ref_side, ref_side))
    if power < len(ref_side) * 1e-5:
        return None
    delta = ref_side - pred_side
    return float(10.0 * math.log10((power + EPS) / (float(np.dot(delta, delta)) + EPS)))


def _chunked_projection_coeff(
    err: np.ndarray,
    ref: np.ndarray,
    chunk_size: int = 262144,
) -> float:
    projection = 0.0
    ref_energy = 0.0
    for start in range(0, ref.shape[1], chunk_size):
        end = start + chunk_size
        r_chunk = ref[:, start:end].astype(np.float64)
        e_chunk = err[:, start:end].astype(np.float64)
        projection += float(np.einsum("ij,ij->", e_chunk, r_chunk, dtype=np.float64))
        ref_energy += float(np.einsum("ij,ij->", r_chunk, r_chunk, dtype=np.float64))
    return float(projection / (ref_energy + EPS))


def compute_vocal_bleed_exp22(
    vocals: np.ndarray,
    inst: np.ndarray,
    pred_i: np.ndarray,
) -> tuple[float, float]:
    """Vocal-into-instrumental bleed coefficient matching Exp10/Exp22 validation."""
    bleed = _chunked_projection_coeff(pred_i - inst, vocals)
    return abs(bleed), bleed


def compute_inst_to_vocal_bleed_exp22(
    vocals: np.ndarray,
    inst: np.ndarray,
    pred_v: np.ndarray,
) -> float:
    """Instrumental-into-vocal bleed coefficient matching train_exp22.py::song_metrics_exp22."""
    return _chunked_projection_coeff(pred_v - vocals, inst)


def compute_musdb_song_metrics(
    song_name: str,
    mixture: np.ndarray,
    vocals: np.ndarray,
    instrumental: np.ndarray,
    pred_v: np.ndarray,
    pred_i: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Compute all 9 MUSDB18-HQ per-song metrics and metadata."""
    for name, arr in (
        ("mixture", mixture),
        ("vocals", vocals),
        ("instrumental", instrumental),
        ("pred_v", pred_v),
        ("pred_i", pred_i),
    ):
        if arr.shape != mixture.shape or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {name} tensor for {song_name}: shape={arr.shape}")

    pred_residual = float(np.max(np.abs(pred_v + pred_i - mixture)))
    if pred_residual > 2e-5 * max(1.0, float(np.max(np.abs(mixture)))):
        raise ValueError(f"Predictions fail mixture consistency for {song_name}: {pred_residual:.3e}")

    lin_diff = mixture.astype(np.float64) - (vocals.astype(np.float64) + instrumental.astype(np.float64))
    linearity_max_abs = float(np.max(np.abs(lin_diff)))
    linearity_rms = float(np.sqrt(np.mean(lin_diff * lin_diff)))

    v_1s_med, v_active = compute_1s_median_sdr(vocals, pred_v, sample_rate=sample_rate)
    i_1s_med, i_active = compute_1s_median_sdr(instrumental, pred_i, sample_rate=sample_rate)
    abs_bleed, signed_bleed = compute_vocal_bleed_exp22(vocals, instrumental, pred_i)
    inst_to_voc_bleed = compute_inst_to_vocal_bleed_exp22(vocals, instrumental, pred_v)

    return {
        "song": song_name,
        "artist_norm": normalize_musdb_artist(song_name),
        "is_train_overlap_artist": is_musdb_train_overlap_song(song_name),
        "frames": int(mixture.shape[1]),
        "duration_sec": float(mixture.shape[1] / sample_rate),
        "vocal_sdr_db": compute_global_csdr(vocals, pred_v),
        "instrumental_sdr_db": compute_global_csdr(instrumental, pred_i),
        "vocal_sdr_1s_median_db": v_1s_med,
        "instrumental_sdr_1s_median_db": i_1s_med,
        "v_side_sdr_db": compute_side_sdr_exp22(vocals, pred_v),
        "i_side_sdr_db": compute_side_sdr_exp22(instrumental, pred_i),
        "abs_vocal_bleed_coeff": float(abs_bleed),
        "signed_vocal_bleed_coeff": float(signed_bleed),
        "inst_to_vocal_bleed_coeff": float(inst_to_voc_bleed),
        "vocal_1s_active_segments": int(v_active),
        "instrumental_1s_active_segments": int(i_active),
        "linearity_max_abs": linearity_max_abs,
        "linearity_rms": linearity_rms,
        "pred_mixture_max_abs": pred_residual,
    }


def _aggregate_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot aggregate empty song list")
    median_metrics: dict[str, float] = {}
    mean_metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    for key in MUSDB_METRIC_KEYS:
        vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
        counts[key] = len(vals)
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            median_metrics[key] = float(np.median(arr))
            mean_metrics[key] = float(np.mean(arr))
        else:
            median_metrics[key] = float("nan")
            mean_metrics[key] = float("nan")
    return {
        "n_songs": len(rows),
        "median": median_metrics,
        "mean": mean_metrics,
        "valid_counts": counts,
    }


def aggregate_musdb_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate MUSDB18-HQ rows across all songs and strict non-train-overlap subset."""
    strict_rows = [r for r in rows if not r["is_train_overlap_artist"]]
    excluded_songs = [r["song"] for r in rows if r["is_train_overlap_artist"]]
    return {
        "all": _aggregate_subset(rows),
        "strict_no_train_artists": {
            **_aggregate_subset(strict_rows),
            "excluded_artists": sorted(MUSDB_TRAIN_OVERLAP_ARTISTS),
            "excluded_songs": sorted(excluded_songs),
        },
    }


def load_exp21_musdb_reference(
    report_path: Path | str | None = EXP21_MUSDB_REPORT_PATH,
) -> dict[str, Any] | None:
    """Read Exp21 MUSDB18-HQ test report JSON (read-only) for direct delta computation."""
    if report_path is None:
        return None
    path = Path(report_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _compare_summary_block(
    exp22_summary: dict[str, Any],
    exp21_summary: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for subset_key in ("all", "strict_no_train_artists"):
        out[subset_key] = {}
        for stat_kind in ("median", "mean"):
            e22_vals = exp22_summary[subset_key][stat_kind]
            e21_vals = exp21_summary[subset_key][stat_kind]
            deltas: dict[str, float | None] = {}
            exp21_aligned: dict[str, float | None] = {}
            for key in MUSDB_METRIC_KEYS:
                v22 = e22_vals.get(key)
                v21 = e21_vals.get(key)
                exp21_aligned[key] = float(v21) if v21 is not None and math.isfinite(float(v21)) else None
                if (
                    v22 is not None
                    and v21 is not None
                    and math.isfinite(float(v22))
                    and math.isfinite(float(v21))
                ):
                    deltas[key] = float(v22) - float(v21)
                else:
                    deltas[key] = None
            out[subset_key][stat_kind] = {
                "exp22": {k: float(e22_vals[k]) for k in MUSDB_METRIC_KEYS},
                "exp21": exp21_aligned,
                "delta": deltas,
            }
    return out


def _paired_song_comparison(
    exp22_songs: list[dict[str, Any]],
    exp21_songs: list[dict[str, Any]],
) -> dict[str, Any]:
    e21_by_song = {r["song"]: r for r in exp21_songs}
    all_deltas: dict[str, float] = {}
    strict_deltas: dict[str, float] = {}
    all_bleed_improved = 0
    strict_bleed_improved = 0

    for r22 in exp22_songs:
        name = r22["song"]
        r21 = e21_by_song.get(name)
        if r21 is None:
            continue
        dv = float(r22["vocal_sdr_db"]) - float(r21["vocal_sdr_db"])
        all_deltas[name] = dv
        if float(r22["abs_vocal_bleed_coeff"]) < float(r21["abs_vocal_bleed_coeff"]):
            all_bleed_improved += 1
        if not r22["is_train_overlap_artist"]:
            strict_deltas[name] = dv
            if float(r22["abs_vocal_bleed_coeff"]) < float(r21["abs_vocal_bleed_coeff"]):
                strict_bleed_improved += 1

    def _pack(d_map: dict[str, float], bleed_wins: int) -> dict[str, Any]:
        vals = list(d_map.values())
        return {
            "n_shared_songs": len(vals),
            "vocal_sdr_songs_improved": int(sum(1 for v in vals if v > 0.0)),
            "abs_bleed_songs_improved": int(bleed_wins),
            "median_song_vocal_sdr_delta_db": float(np.median(vals)) if vals else None,
            "mean_song_vocal_sdr_delta_db": float(np.mean(vals)) if vals else None,
            "per_song_vocal_sdr_delta_db": d_map,
        }

    return {
        "all": _pack(all_deltas, all_bleed_improved),
        "strict_no_train_artists": _pack(strict_deltas, strict_bleed_improved),
    }


def compute_exp21_comparison(
    mode_results: dict[str, Any],
    exp21_report: dict[str, Any],
    exp21_report_path: Path | str,
) -> dict[str, Any] | None:
    """Compute direct aggregate and paired per-song deltas against Exp21 MUSDB18-HQ results."""
    exp21_modes = exp21_report.get("modes", {})
    if "dense" not in exp21_modes:
        return None

    exp21_dense = exp21_modes["dense"]
    exp21_dense_summary = exp21_dense["summary"]

    vs_exp21_dense: dict[str, Any] = {}
    vs_exp21_matched_mode: dict[str, Any] = {}
    paired_vs_exp21_dense: dict[str, Any] = {}

    for mode, m_obj in mode_results.items():
        vs_exp21_dense[mode] = _compare_summary_block(m_obj["summary"], exp21_dense_summary)
        paired_vs_exp21_dense[mode] = _paired_song_comparison(m_obj["songs"], exp21_dense["songs"])
        if mode in exp21_modes:
            vs_exp21_matched_mode[mode] = _compare_summary_block(
                m_obj["summary"], exp21_modes[mode]["summary"]
            )

    return {
        "reference_report_path": str(exp21_report_path),
        "reference_checkpoint": exp21_report.get("checkpoint", {}),
        "reference_dense_anchors": {
            "all_median_vocal_sdr_db": float(exp21_dense_summary["all"]["median"]["vocal_sdr_db"]),
            "strict_median_vocal_sdr_db": float(
                exp21_dense_summary["strict_no_train_artists"]["median"]["vocal_sdr_db"]
            ),
        },
        "vs_exp21_dense": vs_exp21_dense,
        "vs_exp21_matched_mode": vs_exp21_matched_mode,
        "paired_vs_exp21_dense": paired_vs_exp21_dense,
    }


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_delta(val: float | None, base: float | None, digits: int = 4) -> str:
    if val is None or base is None or not (math.isfinite(float(val)) and math.isfinite(float(base))):
        return "N/A"
    return f"{float(val) - float(base):+.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):+.{digits}f}"


def _build_musdb_markdown(report: dict[str, Any]) -> str:
    modes = list(report["modes"].keys())
    base_mode = "baseline" if "baseline" in modes else modes[0]
    cmp_21 = report.get("comparison_vs_exp21")
    anchors = cmp_21.get("reference_dense_anchors") if cmp_21 else None

    lines: list[str] = [
        "# Exp22 MUSDB18-HQ Test Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_utc']}`",
        f"- **Checkpoint**: `{report['checkpoint']['checkpoint_path']}` (step `{report['checkpoint']['step']}`, arm `{report['checkpoint']['arm']}`, params `{report['checkpoint']['n_parameters']:,}`)",
        f"- **Precision / Batch Size**: `{report['precision']}` / `{report['batch_size']}`",
        f"- **Archive**: `{report['archive_path']}` (`{report['n_songs']}` test songs; strict non-overlapping subset `{report['strict_n_songs']}` songs)",
        f"- **Max Stem Linearity Residual (`|mix - (vocals+drums+bass+other)|`)**: `{report['linearity_summary']['max_abs']:.3e}` (mean RMS `{report['linearity_summary']['mean_rms']:.3e}`)",
    ]
    if anchors:
        lines.append(
            f"- **Exp21 Dense Reference (`exp21_eval`)**: `{anchors['all_median_vocal_sdr_db']:.4f}` dB (all-50 median), `{anchors['strict_median_vocal_sdr_db']:.4f}` dB (strict-47 median)"
        )
    lines.append("")

    for subset_key, title in (
        ("all", f"All {report['n_songs']} Official MUSDB18-HQ Test Songs"),
        (
            "strict_no_train_artists",
            f"Strict {report['strict_n_songs']}-Song Subset (Excluding Train Artists: hollowground, skelpolu, thelongwait)",
        ),
    ):
        lines.append(f"## {title}")
        lines.append("")
        for stat_kind in ("median", "mean"):
            lines.append(f"### Song {stat_kind.title()} Comparison")
            lines.append("")
            lines.append(
                "| Mode | Vocal cSDR (dB) | Δ vs Base | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Inst-to-Voc Bleed | Time (s) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            base_vals = report["modes"][base_mode]["summary"][subset_key][stat_kind]
            exp21_dense_vocal = None
            if cmp_21 and base_mode in cmp_21["vs_exp21_dense"]:
                exp21_dense_vocal = cmp_21["vs_exp21_dense"][base_mode][subset_key][stat_kind]["exp21"].get(
                    "vocal_sdr_db"
                )
            for m in modes:
                m_obj = report["modes"][m]
                vals = m_obj["summary"][subset_key][stat_kind]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            f"`{m}`",
                            _fmt_num(vals["vocal_sdr_db"]),
                            "—" if m == base_mode else _fmt_delta(vals["vocal_sdr_db"], base_vals["vocal_sdr_db"]),
                            _fmt_delta(vals["vocal_sdr_db"], exp21_dense_vocal),
                            _fmt_num(vals["instrumental_sdr_db"]),
                            _fmt_num(vals["vocal_sdr_1s_median_db"]),
                            _fmt_num(vals["instrumental_sdr_1s_median_db"]),
                            _fmt_num(vals["v_side_sdr_db"]),
                            _fmt_num(vals["i_side_sdr_db"]),
                            _fmt_num(vals["abs_vocal_bleed_coeff"], 5),
                            _fmt_num(vals["signed_vocal_bleed_coeff"], 5),
                            _fmt_num(vals["inst_to_vocal_bleed_coeff"], 5),
                            f"{m_obj['seconds']:.1f}",
                        ]
                    )
                    + " |"
                )
            lines.append("")

    best_mode = "dense" if "dense" in modes else modes[-1]

    if cmp_21 and best_mode in cmp_21["vs_exp21_dense"]:
        lines.append(f"## Direct Metric Deltas vs Exp21 (`exp21_eval` Dense Mode, Exp22 `{best_mode}`)")
        lines.append("")
        paired = cmp_21["paired_vs_exp21_dense"][best_mode]
        for subset_key, label in (("all", "All-50"), ("strict_no_train_artists", "Strict-47")):
            p_sub = paired[subset_key]
            lines.append(
                f"- **{label} Song Win Rate vs Exp21 `dense`**: Vocal cSDR improved on `{p_sub['vocal_sdr_songs_improved']}/{p_sub['n_shared_songs']}` songs "
                f"(median song Δ `{_fmt_signed(p_sub['median_song_vocal_sdr_delta_db'])}` dB, mean song Δ `{_fmt_signed(p_sub['mean_song_vocal_sdr_delta_db'])}` dB); "
                f"Abs Vocal Bleed reduced on `{p_sub['abs_bleed_songs_improved']}/{p_sub['n_shared_songs']}` songs."
            )
        lines.append("")

        metric_labels = (
            ("vocal_sdr_db", "Vocal cSDR (dB)", 4),
            ("instrumental_sdr_db", "Inst cSDR (dB)", 4),
            ("vocal_sdr_1s_median_db", "Vocal 1s Med (dB)", 4),
            ("instrumental_sdr_1s_median_db", "Inst 1s Med (dB)", 4),
            ("v_side_sdr_db", "V-Side SDR (dB)", 4),
            ("i_side_sdr_db", "I-Side SDR (dB)", 4),
            ("abs_vocal_bleed_coeff", "Abs Vocal Bleed", 5),
            ("signed_vocal_bleed_coeff", "Signed Bleed", 5),
            ("inst_to_vocal_bleed_coeff", "Inst-to-Voc Bleed", 5),
        )
        for subset_key, subset_title in (
            ("all", f"All {report['n_songs']} Songs"),
            ("strict_no_train_artists", f"Strict {report['strict_n_songs']} Songs"),
        ):
            for stat_kind in ("median", "mean"):
                block = cmp_21["vs_exp21_dense"][best_mode][subset_key][stat_kind]
                lines.append(f"### {subset_title} ({stat_kind.title()} vs Exp21 `dense`)")
                lines.append("")
                lines.append(f"| Metric | Exp22 (`{best_mode}`) | Exp21 (`dense`) | Delta (Exp22 - Exp21) |")
                lines.append("|---|---:|---:|---:|")
                for key, disp, digits in metric_labels:
                    v22 = block["exp22"].get(key)
                    v21 = block["exp21"].get(key)
                    dv = block["delta"].get(key)
                    lines.append(
                        f"| {disp} | {_fmt_num(v22, digits)} | {_fmt_num(v21, digits)} | {_fmt_signed(dv, digits)} |"
                    )
                lines.append("")

    per_song_delta = (
        cmp_21["paired_vs_exp21_dense"][best_mode]["all"]["per_song_vocal_sdr_delta_db"]
        if cmp_21 and best_mode in cmp_21["paired_vs_exp21_dense"]
        else {}
    )
    sorted_songs = sorted(report["modes"][best_mode]["songs"], key=lambda r: float(r["vocal_sdr_db"]))
    lines.append(f"## Per-Song Extremes (`{best_mode}` by Global Vocal cSDR)")
    lines.append("")
    for heading, slice_rows in (
        ("Top-5 Hardest Songs", sorted_songs[:5]),
        ("Top-5 Easiest Songs", list(reversed(sorted_songs[-5:]))),
    ):
        lines.append(f"### {heading}")
        lines.append("")
        lines.append(
            "| Song | Vocal cSDR (dB) | Δ vs Exp21 Dense | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed | Inst-to-Voc Bleed |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in slice_rows:
            d21 = per_song_delta.get(r["song"])
            lines.append(
                f"| {r['song']} | {_fmt_num(r['vocal_sdr_db'])} | {_fmt_signed(d21)} | "
                f"{_fmt_num(r['instrumental_sdr_db'])} | {_fmt_num(r['vocal_sdr_1s_median_db'])} | "
                f"{_fmt_num(r['v_side_sdr_db'])} | {_fmt_num(r['abs_vocal_bleed_coeff'], 5)} | "
                f"{_fmt_num(r['inst_to_vocal_bleed_coeff'], 5)} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_eval_musdb(
    *,
    modes: tuple[str, ...] = DEFAULT_MODES,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
    musdb_zip: Path | str | None = None,
    exp21_report_path: Path | str | None = EXP21_MUSDB_REPORT_PATH,
    results_dir: Path | str = RESULTS_DIR,
    device: torch.device | str | None = None,
    model_loader: Callable[..., tuple[torch.nn.Module, dict[str, Any]]] = load_separator_exp22,
) -> dict[str, Any]:
    """Evaluate Exp22 checkpoint on all 50 MUSDB18-HQ test songs across requested modes."""
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    zip_path = resolve_musdb18hq_zip(musdb_zip)
    model, meta = model_loader(checkpoint_path=checkpoint_path, arm=arm, device=target_device)

    mode_results: dict[str, Any] = {}
    with StrictMusdbTestArchive(zip_path) as archive:
        song_names = archive.list_test_songs()
        for mode in modes:
            rows: list[dict[str, Any]] = []
            t0 = perf_counter()
            for idx, song_name in enumerate(song_names, start=1):
                stems = archive.load_test_song(song_name)
                mixture = stems["mixture"]
                vocals = stems["vocals"]
                instrumental = (
                    stems["drums"].astype(np.float64)
                    + stems["bass"].astype(np.float64)
                    + stems["other"].astype(np.float64)
                ).astype(np.float32)

                out = separate_waveform(
                    model,
                    mixture,
                    mode=mode,
                    device=target_device,
                    chunk_samples=DEFAULT_CHUNK_SAMPLES,
                    batch_size=batch_size,
                    precision=precision,
                    mixture_consistency=True,
                )
                row = compute_musdb_song_metrics(
                    song_name,
                    mixture,
                    vocals,
                    instrumental,
                    out["vocals"],
                    out["instrumental"],
                    sample_rate=SAMPLE_RATE,
                )
                row["chunks"] = int(out["chunks"])
                rows.append(row)
                if idx % 10 == 0 or idx == len(song_names):
                    print(
                        f"[musdb:{mode}] {idx}/{len(song_names)} {song_name}: "
                        f"vocal_cSDR={row['vocal_sdr_db']:.3f} dB, inst_cSDR={row['instrumental_sdr_db']:.3f} dB, "
                        f"bleed={row['abs_vocal_bleed_coeff']:.5f}, i2v={row['inst_to_vocal_bleed_coeff']:.5f}",
                        flush=True,
                    )
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            elapsed = perf_counter() - t0
            mode_results[mode] = {
                "seconds": float(elapsed),
                "summary": aggregate_musdb_rows(rows),
                "songs": rows,
            }

    first_rows = mode_results[modes[0]]["songs"]
    exp21_report = load_exp21_musdb_reference(exp21_report_path)
    comparison_vs_exp21 = (
        compute_exp21_comparison(mode_results, exp21_report, exp21_report_path)
        if exp21_report is not None and exp21_report_path is not None
        else None
    )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(zip_path),
        "checkpoint": meta,
        "precision": precision,
        "batch_size": int(batch_size),
        "n_songs": len(first_rows),
        "strict_n_songs": mode_results[modes[0]]["summary"]["strict_no_train_artists"]["n_songs"],
        "linearity_summary": {
            "max_abs": float(max(r["linearity_max_abs"] for r in first_rows)),
            "mean_rms": float(np.mean([r["linearity_rms"] for r in first_rows])),
        },
        "modes": mode_results,
        "comparison_vs_exp21": comparison_vs_exp21,
    }

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "musdb18hq_test_report.json"
    md_path = out_dir / "MUSDB18HQ_TEST_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_musdb_markdown(report), encoding="utf-8")
    print(f"[musdb] Wrote {json_path} and {md_path}", flush=True)
    return report


def _exact_artist_sign_flip_p(deltas_by_artist: dict[str, float]) -> float:
    values = np.asarray([float(v) for _, v in sorted(deltas_by_artist.items())], dtype=np.float64)
    obs = abs(float(np.mean(values)))
    extreme = 0
    total = 1 << len(values)
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        if abs(float(np.mean(np.asarray(signs, dtype=np.float64) * values))) >= obs - 1e-15:
            extreme += 1
    return float(extreme / total)


def run_eval_moises_dev(
    *,
    modes: tuple[str, ...] = DEFAULT_MODES,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
    results_dir: Path | str = RESULTS_DIR,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate inference modes on exp10_scratch/development_cache (requires Admin ACL)."""
    from data import load_roster, open_references, verify_cache
    from metrics import compute_framewise_metrics

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    roster = load_roster()
    development = roster["development"]
    verify_cache(development)
    model, meta = load_separator_exp22(checkpoint_path=checkpoint_path, arm=arm, device=target_device)

    macro_keys = (
        "vocal_sdr_db",
        "instrumental_sdr_db",
        "v_side_sdr_db",
        "i_side_sdr_db",
        "abs_vocal_bleed_coeff",
        "signed_vocal_bleed_coeff",
        "inst_to_vocal_bleed_coeff",
        "vocal_global_csdr_db",
        "instrumental_global_csdr_db",
    )

    mode_results: dict[str, Any] = {}
    for mode in modes:
        rows: list[dict[str, Any]] = []
        t0 = perf_counter()
        for key in development:
            with open_references(development, key) as refs:
                vocals, instrumental = (np.ascontiguousarray(r.T) for r in refs)
            mix = vocals + instrumental
            out = separate_waveform(
                model,
                mix,
                mode=mode,
                device=target_device,
                chunk_samples=DEFAULT_CHUNK_SAMPLES,
                batch_size=batch_size,
                precision=precision,
                mixture_consistency=True,
            )
            pred_v, pred_i = out["vocals"], out["instrumental"]
            v_stats = compute_framewise_metrics(vocals, pred_v, silence_threshold_db=-45.0)
            i_stats = compute_framewise_metrics(instrumental, pred_i, silence_threshold_db=-45.0)
            abs_bleed, signed_bleed = compute_vocal_bleed_exp22(vocals, instrumental, pred_i)
            inst_to_voc_bleed = compute_inst_to_vocal_bleed_exp22(vocals, instrumental, pred_v)
            rows.append(
                {
                    "uuid": key,
                    "artist_key": development[key]["artist_key"],
                    "chunks": int(out["chunks"]),
                    "vocal_sdr_db": float(v_stats["median_sdr_db"]),
                    "instrumental_sdr_db": float(i_stats["median_sdr_db"]),
                    "v_side_sdr_db": compute_side_sdr_exp22(vocals, pred_v),
                    "i_side_sdr_db": compute_side_sdr_exp22(instrumental, pred_i),
                    "abs_vocal_bleed_coeff": float(abs_bleed),
                    "signed_vocal_bleed_coeff": float(signed_bleed),
                    "inst_to_vocal_bleed_coeff": float(inst_to_voc_bleed),
                    "vocal_global_csdr_db": compute_global_csdr(vocals, pred_v),
                    "instrumental_global_csdr_db": compute_global_csdr(instrumental, pred_i),
                    "mixture_max_abs": float(out["mixture_max_abs"]),
                }
            )
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        elapsed = perf_counter() - t0

        by_artist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_artist[r["artist_key"]].append(r)
        per_artist = {
            artist: {k: float(np.mean([r[k] for r in by_artist[artist]])) for k in macro_keys}
            for artist in sorted(by_artist)
        }
        artist_macro = {
            k: float(np.mean([per_artist[a][k] for a in sorted(per_artist)])) for k in macro_keys
        }
        mode_results[mode] = {
            "seconds": float(elapsed),
            "artist_macro": artist_macro,
            "per_artist": per_artist,
            "songs": rows,
        }
        print(
            f"[moises-dev:{mode}] vocal_sdr_db={artist_macro['vocal_sdr_db']:.4f} dB, "
            f"inst_sdr_db={artist_macro['instrumental_sdr_db']:.4f} dB, "
            f"v_side={artist_macro['v_side_sdr_db']:.4f} dB, "
            f"bleed={artist_macro['abs_vocal_bleed_coeff']:.5f} ({elapsed:.1f}s)",
            flush=True,
        )

    base_mode = "baseline" if "baseline" in modes else modes[0]
    deltas_vs_base: dict[str, Any] = {}
    for m in modes:
        if m == base_mode:
            continue
        deltas_vs_base[m] = {}
        for k in macro_keys:
            by_art = {
                a: mode_results[m]["per_artist"][a][k] - mode_results[base_mode]["per_artist"][a][k]
                for a in sorted(mode_results[m]["per_artist"])
            }
            deltas_vs_base[m][k] = {
                "delta": mode_results[m]["artist_macro"][k] - mode_results[base_mode]["artist_macro"][k],
                "exact_p_two_sided": _exact_artist_sign_flip_p(by_art),
            }

    stored_ref = meta.get("artist_macro") or {}
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": meta,
        "precision": precision,
        "batch_size": int(batch_size),
        "stored_validation_reference": stored_ref,
        "modes": mode_results,
        "deltas_vs_baseline": deltas_vs_base,
    }

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "moisesdb_dev_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[moises-dev] Wrote {json_path}", flush=True)
    return report


def run_smoke_test(
    *,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Fast synthetic GPU smoke test on 2x 6-second tracks across inference modes + file CLI round-trip."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU smoke test requires CUDA")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_start = perf_counter()

    model, meta = load_separator_exp22(checkpoint_path=checkpoint_path, arm=arm, device=device)

    rng = np.random.default_rng(2026)
    n_samples = 6 * SAMPLE_RATE
    t = np.linspace(0.0, 6.0, n_samples, endpoint=False, dtype=np.float32)

    tracks: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx in range(2):
        f0 = 220.0 * (idx + 1)
        v_l = 0.22 * np.sin(2.0 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 1.5 * t))
        v_r = 0.16 * np.sin(2.0 * np.pi * f0 * t + 0.3) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 1.5 * t))
        vocals = np.stack([v_l, v_r], axis=0).astype(np.float32)
        inst = (0.12 * rng.standard_normal((2, n_samples))).astype(np.float32)
        inst[0] += 0.18 * np.sin(2.0 * np.pi * 110.0 * t)
        inst[1] += 0.14 * np.cos(2.0 * np.pi * 165.0 * t)
        mix = (vocals + inst).astype(np.float32)
        tracks.append((f"Synthetic Artist {idx+1} - Smoke Track {idx+1}", mix, vocals, inst))

    mode_timings: dict[str, float] = {}
    for mode in INFERENCE_MODES:
        rows = []
        t_m0 = perf_counter()
        for song_name, mix, vocals, inst in tracks:
            res = separate_waveform(
                model,
                mix,
                mode=mode,
                device=device,
                chunk_samples=DEFAULT_CHUNK_SAMPLES,
                batch_size=batch_size,
                precision=precision,
                mixture_consistency=True,
            )
            row = compute_musdb_song_metrics(
                song_name, mix, vocals, inst, res["vocals"], res["instrumental"], sample_rate=SAMPLE_RATE
            )
            rows.append(row)
        agg = aggregate_musdb_rows(rows)
        torch.cuda.synchronize(device)
        mode_timings[mode] = perf_counter() - t_m0
        assert math.isfinite(agg["all"]["median"]["vocal_sdr_db"])

    mix0 = tracks[0][1]
    out_lr = separate_waveform(
        model, mix0, mode="dense_lr_tta", device=device, batch_size=batch_size, precision=precision
    )
    out_rl = separate_waveform(
        model,
        np.ascontiguousarray(mix0[::-1, :]),
        mode="dense_lr_tta",
        device=device,
        batch_size=batch_size,
        precision=precision,
    )
    lr_equiv_err = float(
        max(
            np.max(np.abs(out_lr["vocals"] - out_rl["vocals"][::-1, :])),
            np.max(np.abs(out_lr["instrumental"] - out_rl["instrumental"][::-1, :])),
        )
    )
    if lr_equiv_err > 1e-4:
        raise AssertionError(f"dense_lr_tta L/R equivariance error too large: {lr_equiv_err:.3e}")

    tmp_dir = Path(mkdtemp(prefix="exp22_smoke_"))
    try:
        in_wav = tmp_dir / "smoke_mix.wav"
        out_dir = tmp_dir / "separated"
        sf.write(str(in_wav), mix0.T, SAMPLE_RATE, subtype="FLOAT")
        file_summary = separate_audio_file(
            in_wav,
            out_dir,
            model=model,
            model_meta=meta,
            mode="dense",
            batch_size=batch_size,
            precision=precision,
            subtype="PCM_24",
            device=device,
        )
        v_audio, v_sr = sf.read(file_summary["vocals_path"], dtype="float32", always_2d=True)
        i_audio, i_sr = sf.read(file_summary["instrumental_path"], dtype="float32", always_2d=True)
        if v_sr != SAMPLE_RATE or i_sr != SAMPLE_RATE:
            raise AssertionError(f"Unexpected output sample rate: {v_sr}, {i_sr}")
        if v_audio.shape != (n_samples, 2) or i_audio.shape != (n_samples, 2):
            raise AssertionError(f"Unexpected output shapes: {v_audio.shape}, {i_audio.shape}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    torch.cuda.synchronize(device)
    total_sec = perf_counter() - t_start
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_res = torch.cuda.max_memory_reserved(device)

    summary = {
        "device": torch.cuda.get_device_name(device),
        "checkpoint_step": meta.get("step"),
        "n_parameters": meta.get("n_parameters"),
        "precision": precision,
        "batch_size": batch_size,
        "mode_timings_sec": mode_timings,
        "lr_equivariance_max_abs": lr_equiv_err,
        "peak_allocated_mib": peak_alloc / MIB,
        "peak_reserved_mib": peak_res / MIB,
        "peak_allocated_gib": peak_alloc / GIB,
        "peak_reserved_gib": peak_res / GIB,
        "total_smoke_sec": total_sec,
    }
    print(
        f"[smoke-test] PASS on {summary['device']} | params={summary['n_parameters']:,} | step={summary['checkpoint_step']}\n"
        f"  mode timings: baseline={mode_timings['baseline']:.3f}s, dense={mode_timings['dense']:.3f}s, "
        f"dense_lr_tta={mode_timings['dense_lr_tta']:.3f}s\n"
        f"  dense_lr_tta L/R equivariance max_abs_err={lr_equiv_err:.3e}\n"
        f"  peak VRAM: allocated={summary['peak_allocated_mib']:.1f} MiB ({summary['peak_allocated_gib']:.3f} GiB), "
        f"reserved={summary['peak_reserved_mib']:.1f} MiB ({summary['peak_reserved_gib']:.3f} GiB)\n"
        f"  total smoke test time: {total_sec:.2f}s",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exp22 MUSDB18-HQ test benchmark, MoisesDB dev evaluator, and GPU smoke test."
    )
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(
        "--eval-musdb",
        action="store_true",
        help="Run benchmark on all 50 test/ songs inside D:\\musdb18hq.zip (default action).",
    )
    group.add_argument(
        "--eval-moises-dev",
        action="store_true",
        help="Run benchmark on exp10_scratch/development_cache (Admin PowerShell).",
    )
    group.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast synthetic GPU smoke test across inference modes and file separation.",
    )
    group.add_argument(
        "--separate-file",
        type=Path,
        default=None,
        help="Separate a single local audio file (WAV/FLAC) into --out-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for --separate-file.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=INFERENCE_MODES,
        default=list(DEFAULT_MODES),
        help="Inference modes to evaluate (default: baseline dense; dense_lr_tta skipped unless requested).",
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
        help="Checkpoint weights arm (default: ema).",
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
        help="Inference precision (default: fp32).",
    )
    parser.add_argument(
        "--subtype",
        choices=("PCM_24", "FLOAT"),
        default="PCM_24",
        help="Output WAV encoding subtype for --separate-file (default: PCM_24).",
    )
    parser.add_argument(
        "--no-mixture-consistency",
        action="store_true",
        help="Use raw model instrumental output instead of mixture - vocals for --separate-file.",
    )
    parser.add_argument(
        "--musdb-zip",
        type=Path,
        default=None,
        help="Optional explicit path to musdb18hq.zip.",
    )
    parser.add_argument(
        "--exp21-report",
        type=Path,
        default=EXP21_MUSDB_REPORT_PATH,
        help=f"Exp21 MUSDB18-HQ report JSON for direct deltas (default: {EXP21_MUSDB_REPORT_PATH}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory to write evaluation reports (default: {RESULTS_DIR}).",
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
    modes = tuple(dict.fromkeys(args.modes))

    if args.smoke_test:
        run_smoke_test(
            checkpoint_path=args.checkpoint,
            arm=args.arm,
            batch_size=args.batch_size,
            precision=args.precision,
        )
        return 0
    if args.separate_file is not None:
        if args.out_dir is None:
            parser.error("--out-dir is required when using --separate-file")
        separate_audio_file(
            args.separate_file,
            args.out_dir,
            checkpoint_path=args.checkpoint,
            arm=args.arm,
            mode=modes[-1],
            batch_size=args.batch_size,
            precision=args.precision,
            subtype=args.subtype,
            mixture_consistency=not args.no_mixture_consistency,
            device=args.device,
        )
        return 0
    if args.eval_moises_dev:
        run_eval_moises_dev(
            modes=modes,
            checkpoint_path=args.checkpoint,
            arm=args.arm,
            batch_size=args.batch_size,
            precision=args.precision,
            results_dir=args.results_dir,
            device=args.device,
        )
        return 0

    run_eval_musdb(
        modes=modes,
        checkpoint_path=args.checkpoint,
        arm=args.arm,
        batch_size=args.batch_size,
        precision=args.precision,
        musdb_zip=args.musdb_zip,
        exp21_report_path=args.exp21_report,
        results_dir=args.results_dir,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
