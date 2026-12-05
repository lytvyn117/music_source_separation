"""MUSDB18-HQ test benchmark, MoisesDB dev TTA evaluator, and GPU smoke test for Exp21."""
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
from typing import Any
from zipfile import ZipFile, ZipInfo

import numpy as np
import soundfile as sf
import torch

EXP21_EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21_EVAL_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_EVAL_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from infer_exp21 import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CHUNK_SAMPLES,
    DEFAULT_CONFIG_PATH,
    INFERENCE_MODES,
    SAMPLE_RATE,
    load_separator_exp21,
    separate_audio_file,
    separate_waveform,
)

RESULTS_DIR = EXP21_EVAL_DIR / "results"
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
)
EPS = 1e-8
GIB = 1024**3
MIB = 1024**2


class MusdbGuardError(ValueError):
    """Raised when an archive path violates the strict test/-only MUSDB18-HQ boundary."""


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
    """Locate musdb18hq.zip from explicit argument or config_exp21.json candidates."""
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


def compute_side_sdr_exp21(ref: np.ndarray, pred: np.ndarray) -> float | None:
    """Stereo side-channel SDR matching exp10_scratch/validation.py::side_sdr."""
    ref_side = (ref[0].astype(np.float64) - ref[1].astype(np.float64)) * 0.5
    pred_side = (pred[0].astype(np.float64) - pred[1].astype(np.float64)) * 0.5
    power = float(np.dot(ref_side, ref_side))
    if power < len(ref_side) * 1e-5:
        return None
    delta = ref_side - pred_side
    return float(10.0 * math.log10((power + EPS) / (float(np.dot(delta, delta)) + EPS)))


def compute_vocal_bleed_exp21(
    vocals: np.ndarray,
    inst: np.ndarray,
    pred_i: np.ndarray,
) -> tuple[float, float]:
    """Vocal-into-instrumental bleed coefficient matching Exp10/Exp21 validation."""
    projection = 0.0
    v_energy = 0.0
    for start in range(0, vocals.shape[1], 262144):
        end = start + 262144
        v_chunk = vocals[:, start:end].astype(np.float64)
        err_i = pred_i[:, start:end].astype(np.float64) - inst[:, start:end].astype(np.float64)
        projection += float(np.einsum("ij,ij->", err_i, v_chunk, dtype=np.float64))
        v_energy += float(np.einsum("ij,ij->", v_chunk, v_chunk, dtype=np.float64))
    bleed = projection / (v_energy + EPS)
    return abs(bleed), bleed


def compute_musdb_song_metrics(
    song_name: str,
    mixture: np.ndarray,
    vocals: np.ndarray,
    instrumental: np.ndarray,
    pred_v: np.ndarray,
    pred_i: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Compute all MUSDB18-HQ per-song metrics and metadata."""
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
    abs_bleed, signed_bleed = compute_vocal_bleed_exp21(vocals, instrumental, pred_i)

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
        "v_side_sdr_db": compute_side_sdr_exp21(vocals, pred_v),
        "i_side_sdr_db": compute_side_sdr_exp21(instrumental, pred_i),
        "abs_vocal_bleed_coeff": float(abs_bleed),
        "signed_vocal_bleed_coeff": float(signed_bleed),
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
        vals = [float(r[key]) for r in rows if r[key] is not None and math.isfinite(float(r[key]))]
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


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_delta(val: float | None, base: float | None, digits: int = 4) -> str:
    if val is None or base is None or not (math.isfinite(float(val)) and math.isfinite(float(base))):
        return "N/A"
    return f"{float(val) - float(base):+.{digits}f}"


def _build_musdb_markdown(report: dict[str, Any]) -> str:
    modes = list(report["modes"].keys())
    base_mode = "baseline" if "baseline" in modes else modes[0]
    lines: list[str] = [
        "# Exp21 MUSDB18-HQ Test Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_utc']}`",
        f"- **Checkpoint**: `{report['checkpoint']['checkpoint_path']}` (step `{report['checkpoint']['step']}`, arm `{report['checkpoint']['arm']}`, params `{report['checkpoint']['n_parameters']:,}`)",
        f"- **Precision / Batch Size**: `{report['precision']}` / `{report['batch_size']}`",
        f"- **Archive**: `{report['archive_path']}` (`{report['n_songs']}` test songs; strict non-overlapping subset `{report['strict_n_songs']}` songs)",
        f"- **Max Stem Linearity Residual (`|mix - (vocals+drums+bass+other)|`)**: `{report['linearity_summary']['max_abs']:.3e}` (mean RMS `{report['linearity_summary']['mean_rms']:.3e}`)",
        "",
    ]

    for subset_key, title in (
        ("all", f"All {report['n_songs']} Official MUSDB18-HQ Test Songs"),
        ("strict_no_train_artists", f"Strict {report['strict_n_songs']}-Song Subset (Excluding Train Artists: hollowground, skelpolu, thelongwait)"),
    ):
        lines.append(f"## {title}")
        lines.append("")
        for stat_kind in ("median", "mean"):
            lines.append(f"### Song {stat_kind.title()} Comparison")
            lines.append("")
            lines.append(
                "| Mode | Vocal cSDR (dB) | Δ vs Base | Inst cSDR (dB) | Vocal 1s Med (dB) | Inst 1s Med (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Vocal Bleed | Signed Bleed | Time (s) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            base_vals = report["modes"][base_mode]["summary"][subset_key][stat_kind]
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
                            _fmt_num(vals["instrumental_sdr_db"]),
                            _fmt_num(vals["vocal_sdr_1s_median_db"]),
                            _fmt_num(vals["instrumental_sdr_1s_median_db"]),
                            _fmt_num(vals["v_side_sdr_db"]),
                            _fmt_num(vals["i_side_sdr_db"]),
                            _fmt_num(vals["abs_vocal_bleed_coeff"], 5),
                            _fmt_num(vals["signed_vocal_bleed_coeff"], 5),
                            f"{m_obj['seconds']:.1f}",
                        ]
                    )
                    + " |"
                )
            lines.append("")

    best_mode = "dense_lr_tta" if "dense_lr_tta" in modes else modes[-1]
    sorted_songs = sorted(report["modes"][best_mode]["songs"], key=lambda r: float(r["vocal_sdr_db"]))
    lines.append(f"## Per-Song Extremes (`{best_mode}` by Global Vocal cSDR)")
    lines.append("")
    for heading, slice_rows in (("Top-5 Hardest Songs", sorted_songs[:5]), ("Top-5 Easiest Songs", list(reversed(sorted_songs[-5:])))):
        lines.append(f"### {heading}")
        lines.append("")
        lines.append("| Song | Vocal cSDR (dB) | Inst cSDR (dB) | Vocal 1s Med (dB) | V-Side SDR (dB) | Abs Bleed |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for r in slice_rows:
            lines.append(
                f"| {r['song']} | {_fmt_num(r['vocal_sdr_db'])} | {_fmt_num(r['instrumental_sdr_db'])} | "
                f"{_fmt_num(r['vocal_sdr_1s_median_db'])} | {_fmt_num(r['v_side_sdr_db'])} | {_fmt_num(r['abs_vocal_bleed_coeff'], 5)} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_eval_musdb(
    *,
    modes: tuple[str, ...] = INFERENCE_MODES,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
    musdb_zip: Path | str | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate Exp21 checkpoint on all 50 MUSDB18-HQ test songs across requested modes."""
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    zip_path = resolve_musdb18hq_zip(musdb_zip)
    model, meta = load_separator_exp21(checkpoint_path=checkpoint_path, arm=arm, device=target_device)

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
                        f"vocal_cSDR={row['vocal_sdr_db']:.3f} dB, inst_cSDR={row['instrumental_sdr_db']:.3f} dB",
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
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "musdb18hq_test_report.json"
    md_path = RESULTS_DIR / "MUSDB18HQ_TEST_REPORT.md"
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
    modes: tuple[str, ...] = INFERENCE_MODES,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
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
    model, meta = load_separator_exp21(checkpoint_path=checkpoint_path, arm=arm, device=target_device)

    macro_keys = (
        "vocal_sdr_db",
        "instrumental_sdr_db",
        "v_side_sdr_db",
        "i_side_sdr_db",
        "abs_vocal_bleed_coeff",
        "signed_vocal_bleed_coeff",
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
            abs_bleed, signed_bleed = compute_vocal_bleed_exp21(vocals, instrumental, pred_i)
            rows.append(
                {
                    "uuid": key,
                    "artist_key": development[key]["artist_key"],
                    "chunks": int(out["chunks"]),
                    "vocal_sdr_db": float(v_stats["median_sdr_db"]),
                    "instrumental_sdr_db": float(i_stats["median_sdr_db"]),
                    "v_side_sdr_db": compute_side_sdr_exp21(vocals, pred_v),
                    "i_side_sdr_db": compute_side_sdr_exp21(instrumental, pred_i),
                    "abs_vocal_bleed_coeff": float(abs_bleed),
                    "signed_vocal_bleed_coeff": float(signed_bleed),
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

    lines = [
        "# Exp21 MoisesDB Development Set TTA Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_utc']}`",
        f"- **Checkpoint**: `{meta['checkpoint_path']}` (step `{meta['step']}`, arm `{meta['arm']}`)",
        f"- **Stored Validation Reference (`vocal_sdr_db`)**: `{_fmt_num(stored_ref.get('vocal_sdr_db'))}` dB",
        "",
        "| Mode | Vocal SDR (dB) | Δ vs Base (p) | Inst SDR (dB) | V-Side SDR (dB) | I-Side SDR (dB) | Abs Bleed | Global Vocal cSDR (dB) | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in modes:
        am = mode_results[m]["artist_macro"]
        if m == base_mode:
            d_str = "—"
        else:
            d_obj = deltas_vs_base[m]["vocal_sdr_db"]
            d_str = f"{d_obj['delta']:+.4f} (p={d_obj['exact_p_two_sided']:.4f})"
        lines.append(
            f"| `{m}` | {_fmt_num(am['vocal_sdr_db'])} | {d_str} | {_fmt_num(am['instrumental_sdr_db'])} | "
            f"{_fmt_num(am['v_side_sdr_db'])} | {_fmt_num(am['i_side_sdr_db'])} | "
            f"{_fmt_num(am['abs_vocal_bleed_coeff'], 5)} | {_fmt_num(am['vocal_global_csdr_db'])} | "
            f"{mode_results[m]['seconds']:.1f} |"
        )
    lines.append("")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "moisesdb_dev_tta_report.json"
    md_path = RESULTS_DIR / "MOISESDB_DEV_TTA_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[moises-dev] Wrote {json_path} and {md_path}", flush=True)
    return report


def run_smoke_test(
    *,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    arm: str = "ema",
    batch_size: int = 8,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Fast synthetic GPU smoke test on 2x 6-second tracks across all 3 modes + file CLI round-trip."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU smoke test requires CUDA")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t_start = perf_counter()

    model, meta = load_separator_exp21(checkpoint_path=checkpoint_path, arm=arm, device=device)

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

    # L/R equivariance check for dense_lr_tta on GPU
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

    # Temporary file separation round-trip
    tmp_dir = Path(mkdtemp(prefix="exp21_smoke_"))
    try:
        in_wav = tmp_dir / "smoke_mix.wav"
        out_dir = tmp_dir / "separated"
        sf.write(str(in_wav), mix0.T, SAMPLE_RATE, subtype="FLOAT")
        file_summary = separate_audio_file(
            in_wav,
            out_dir,
            model=model,
            model_meta=meta,
            mode="dense_lr_tta",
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

    if tmp_dir.exists():
        raise AssertionError(f"Failed to remove temp dir: {tmp_dir}")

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
        description="Exp21 MUSDB18-HQ test benchmark, MoisesDB dev TTA evaluator, and GPU smoke test."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--eval-musdb",
        action="store_true",
        help="Run benchmark on all 50 test/ songs inside D:\\musdb18hq.zip.",
    )
    group.add_argument(
        "--eval-moises-dev",
        action="store_true",
        help="Run TTA benchmark on exp10_scratch/development_cache (Admin PowerShell).",
    )
    group.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast synthetic GPU smoke test across all 3 modes and file separation.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=INFERENCE_MODES,
        default=list(INFERENCE_MODES),
        help="Inference modes to evaluate (default: baseline dense dense_lr_tta).",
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
        "--musdb-zip",
        type=Path,
        default=None,
        help="Optional explicit path to musdb18hq.zip.",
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
    if args.eval_musdb:
        run_eval_musdb(
            modes=modes,
            checkpoint_path=args.checkpoint,
            arm=args.arm,
            batch_size=args.batch_size,
            precision=args.precision,
            musdb_zip=args.musdb_zip,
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
            device=args.device,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
