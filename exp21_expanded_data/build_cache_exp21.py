"""Multi-dataset cache builder for Exp21 (MoisesDB strict + silent-tail + acoustic-bleed-screened + MUSDB18-HQ train)."""
import sys

sys.dont_write_bytecode = True

import argparse
from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import struct
from tempfile import mkdtemp
import zipfile

import numpy as np
import soundfile as sf

EXP21_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21_DIR.parent
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import read_json, write_json
from data import RestrictedArchive, load_roster
from data_exp21 import (
    DEFAULT_RMS_HOP_FRAMES,
    GIB,
    _is_valid_song_npy,
    compute_song_index_entry_exp21,
    normalize_artist_key,
    rmtree_force,
    summarize_dataset_sampling_balance,
    verify_train_cache_exp21,
)
from loader import RATE, Shard, mapped
from scratch_model import SEGMENT

BLOCKED_MOISESDB_SPLITS = frozenset({"development", "development_excluded", "artist_reserve"})
MUSDB_STEMS = ("vocals.wav", "drums.wav", "bass.wav", "other.wav", "mixture.wav")
_STEM_CACHE_SUBDIR = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_blocked_sets(moises_manifest: dict, roster: dict | None = None) -> tuple[set[str], set[str]]:
    """Collect all blocked UUIDs and normalized artist keys from development/excluded/artist_reserve splits."""
    blocked_uuids: set[str] = set()
    blocked_artists: set[str] = set()
    for rec in moises_manifest.get("recordings", []):
        if rec.get("current_split") in BLOCKED_MOISESDB_SPLITS:
            uuid = str(rec.get("track_uuid", "")).strip()
            if uuid:
                blocked_uuids.add(uuid)
            artist_id = str(rec.get("artist_identifier", "")).strip()
            if artist_id:
                blocked_artists.add(artist_id)
            artist_name = str(rec.get("artist", "")).strip()
            if artist_name:
                blocked_artists.add(normalize_artist_key(artist_name, strip_feat=True))
                blocked_artists.add(normalize_artist_key(artist_name, strip_feat=False))
    if roster is not None:
        for uuid, row in roster.get("development", {}).items():
            blocked_uuids.add(str(uuid))
            ak = str(row.get("artist_key", "")).strip()
            if ak:
                blocked_artists.add(ak)
                blocked_artists.add(normalize_artist_key(ak, strip_feat=True))
                blocked_artists.add(normalize_artist_key(ak, strip_feat=False))
    return blocked_uuids, blocked_artists


def assert_not_holdout(
    song_id: str,
    artist_name_or_key: str,
    blocked_uuids: set[str],
    blocked_artists: set[str],
    context: str,
) -> str:
    """Verify neither song_id nor normalized artist overlaps with blocked holdout/development splits."""
    if song_id in blocked_uuids:
        raise ValueError(f"Holdout isolation violation ({context}): blocked UUID {song_id}")
    norm_strip = normalize_artist_key(artist_name_or_key, strip_feat=True)
    norm_full = normalize_artist_key(artist_name_or_key, strip_feat=False)
    if not norm_strip:
        raise ValueError(f"Empty normalized artist key for {artist_name_or_key!r} ({context})")
    if norm_strip in blocked_artists or norm_full in blocked_artists:
        raise ValueError(
            f"Holdout isolation violation ({context}): artist {artist_name_or_key!r} "
            f"(normalized={norm_strip!r}) overlaps blocked splits"
        )
    return norm_strip


class RestrictedMusdbArchive:
    """Read-only zip wrapper that strictly forbids accessing any entry outside train/."""

    def __init__(self, archive_path: Path):
        self.archive_path = Path(archive_path)
        self._zf: zipfile.ZipFile | None = None
        self._train_folders: list[str] = []

    def __enter__(self) -> "RestrictedMusdbArchive":
        self._zf = zipfile.ZipFile(self.archive_path, "r")
        folders = set()
        for name in self._zf.namelist():
            norm = name.replace("\\", "/")
            if norm.startswith("train/") and norm.endswith(".wav"):
                parts = norm.split("/")
                if len(parts) == 3 and parts[1]:
                    folders.add(parts[1])
        self._train_folders = sorted(folders)
        return self

    def __exit__(self, *exc) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    @property
    def train_folders(self) -> list[str]:
        return list(self._train_folders)

    def _validate_entry(self, entry_name: str) -> str:
        norm = entry_name.replace("\\", "/")
        if not norm.startswith("train/") or "/../" in norm or norm.startswith("test/"):
            raise ValueError(f"Forbidden MUSDB18-HQ path outside train/: {entry_name!r}")
        return norm

    def has_entry(self, entry_name: str) -> bool:
        if self._zf is None:
            raise RuntimeError("RestrictedMusdbArchive must be entered as a context manager")
        norm = self._validate_entry(entry_name)
        try:
            self._zf.getinfo(norm)
            return True
        except KeyError:
            return False

    def read(self, entry_name: str) -> bytes:
        if self._zf is None:
            raise RuntimeError("RestrictedMusdbArchive must be entered as a context manager")
        norm = self._validate_entry(entry_name)
        return self._zf.read(norm)


def resolve_moisesdb_archive(cfg: dict, override: Path | None = None) -> Path:
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    env_override = os.environ.get("MOISESDB_ARCHIVE")
    if env_override:
        candidates.append(Path(env_override))
    for item in cfg.get("moisesdb_archive_candidates", []):
        candidates.append(Path(item))
    expected_bytes = int(cfg.get("expected_archive_bytes", 0))
    for cand in candidates:
        if cand.is_file():
            if expected_bytes > 0 and override is None and not env_override and cand.stat().st_size != expected_bytes:
                raise ValueError(f"MoisesDB archive size mismatch at {cand}: {cand.stat().st_size} != {expected_bytes}")
            return cand
    raise FileNotFoundError(f"MoisesDB archive not found in candidates: {[str(c) for c in candidates]}")


def resolve_musdb_archive(cfg: dict, override: Path | None = None) -> Path:
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    env_override = os.environ.get("MUSDB18HQ_ARCHIVE")
    if env_override:
        candidates.append(Path(env_override))
    for item in cfg.get("musdb18hq_archive_candidates", []):
        candidates.append(Path(item))
    expected_bytes = int(cfg.get("expected_musdb18hq_archive_bytes", 0))
    for cand in candidates:
        if cand.is_file():
            if expected_bytes > 0 and override is None and not env_override and cand.stat().st_size != expected_bytes:
                raise ValueError(
                    f"MUSDB18-HQ archive size mismatch at {cand}: {cand.stat().st_size} != {expected_bytes}"
                )
            return cand
    raise FileNotFoundError(f"MUSDB18-HQ archive not found in candidates: {[str(c) for c in candidates]}")


def parse_wav_bext_time_reference(wav_bytes: bytes) -> int | None:
    """Parse BWF 'bext' TimeReference (uint64 LE at payload offset 338..346) anywhere in RIFF chunks."""
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    total = len(wav_bytes)
    while pos + 8 <= total:
        cid = wav_bytes[pos : pos + 4]
        csz = struct.unpack("<I", wav_bytes[pos + 4 : pos + 8])[0]
        payload_start = pos + 8
        payload_end = payload_start + csz
        if payload_end > total:
            break
        if cid == b"bext" and csz >= 346:
            return int(struct.unpack("<Q", wav_bytes[payload_start + 338 : payload_start + 346])[0])
        pos = payload_end + (csz & 1)
    return None


def write_song_npy_atomic(npy_path: Path, vocal_lr: np.ndarray, inst_lr: np.ndarray) -> int:
    """Atomically write [2, frames, 2] float32 .npy array from [2, frames] vocal & inst stems."""
    if vocal_lr.shape != inst_lr.shape or vocal_lr.ndim != 2 or vocal_lr.shape[0] != 2:
        raise ValueError(f"Expected [2, frames] stems, got vocal={vocal_lr.shape}, inst={inst_lr.shape}")
    frames = vocal_lr.shape[1]
    npy_path = Path(npy_path)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = npy_path.with_name(f".tmp_{npy_path.stem}_{os.getpid()}.npy")
    try:
        arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(2, frames, 2))
        arr[0] = vocal_lr.T.astype(np.float32, copy=False)
        arr[1] = inst_lr.T.astype(np.float32, copy=False)
        arr.flush()
        mmap_obj = getattr(arr, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()
        del arr
        os.replace(tmp_path, npy_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return int(npy_path.stat().st_size)


def compute_acoustic_bleed_metrics(
    vocal_lr: np.ndarray,
    inst_lr: np.ndarray,
    *,
    sample_rate: int = RATE,
    lag_ms: float = 20.0,
    vocal_active_rms_threshold: float = 0.01,
    quiet_top_fraction: float = 0.25,
) -> dict:
    """Compute lagged (+-20 ms) normalized cross-correlation and zero-lag projection bleed on vocal-active 1s frames."""
    if vocal_lr.shape != inst_lr.shape or vocal_lr.ndim != 2 or vocal_lr.shape[0] != 2:
        raise ValueError(f"Expected [2, T] arrays, got vocal={vocal_lr.shape}, inst={inst_lr.shape}")
    total_frames = vocal_lr.shape[1]
    if total_frames < 1:
        raise ValueError("Empty audio passed to compute_acoustic_bleed_metrics")

    win = min(int(sample_rate), total_frames)
    n_win = total_frames // win
    usable = n_win * win
    v_blocks = vocal_lr[:, :usable].reshape(2, n_win, win).astype(np.float64, copy=False)
    i_blocks = inst_lr[:, :usable].reshape(2, n_win, win).astype(np.float64, copy=False)
    win_rms = np.sqrt(np.mean(v_blocks * v_blocks, axis=(0, 2)))

    if float(np.max(win_rms)) <= 1e-6:
        return {
            "active_1s_frames": 0,
            "total_1s_frames": int(n_win),
            "max_lag_abs_corr_max_lr": 0.0,
            "max_lag_abs_corr_avg_lr": 0.0,
            "best_lag_samples": 0,
            "best_lag_ms": 0.0,
            "zero_lag_abs_proj_v_to_i": 0.0,
            "zero_lag_abs_proj_i_to_v": 0.0,
            "zero_lag_abs_proj": 0.0,
        }

    active_idx = np.where(win_rms >= float(vocal_active_rms_threshold))[0]
    if len(active_idx) == 0:
        k = max(1, math.ceil(float(quiet_top_fraction) * n_win))
        active_idx = np.sort(np.argsort(-win_rms)[:k])

    va = v_blocks[:, active_idx, :].reshape(2, -1)
    ia = i_blocks[:, active_idx, :].reshape(2, -1)
    dot0 = float(np.sum(va * ia))
    ev = float(np.sum(va * va))
    ei = float(np.sum(ia * ia))
    proj_v_to_i = abs(dot0) / (ev + 1e-12) if ev > 1e-12 else 0.0
    proj_i_to_v = abs(dot0) / (ei + 1e-12) if ei > 1e-12 else 0.0
    zero_lag_abs_proj = max(proj_v_to_i, proj_i_to_v)

    max_lag = int(round((float(lag_ms) / 1000.0) * sample_rate))
    n_lags = 2 * max_lag + 1
    sum_cc = np.zeros((2, n_lags), dtype=np.float64)
    ev_c = np.zeros(2, dtype=np.float64)
    ei_c = np.zeros(2, dtype=np.float64)
    nfft = 1 << ((win + 2 * max_lag) + win - 1).bit_length()

    for idx in active_idx:
        s = int(idx) * win
        e = s + win
        lo = max(0, s - max_lag)
        hi = min(total_frames, e + max_lag)
        pad_lo = max(0, -(s - max_lag))
        pad_hi = max(0, (e + max_lag) - total_frames)
        for ch in (0, 1):
            v_seg = vocal_lr[ch, s:e].astype(np.float64, copy=False)
            i_seg = inst_lr[ch, s:e].astype(np.float64, copy=False)
            ev_c[ch] += float(np.sum(v_seg * v_seg))
            ei_c[ch] += float(np.sum(i_seg * i_seg))
            i_ext = inst_lr[ch, lo:hi].astype(np.float64, copy=False)
            if pad_lo > 0 or pad_hi > 0:
                i_ext = np.pad(i_ext, (pad_lo, pad_hi))
            cc = np.fft.irfft(
                np.fft.rfft(i_ext, nfft) * np.conj(np.fft.rfft(v_seg, nfft)),
                nfft,
            )[:n_lags]
            sum_cc[ch] += cc

    corr_lr = np.zeros((2, n_lags), dtype=np.float64)
    for ch in (0, 1):
        denom_sq = ev_c[ch] * ei_c[ch]
        if denom_sq > 1e-24:
            corr_lr[ch] = np.abs(sum_cc[ch]) / math.sqrt(denom_sq)

    avg_curve = 0.5 * (corr_lr[0] + corr_lr[1])
    max_curve = np.maximum(corr_lr[0], corr_lr[1])
    best_idx = int(np.argmax(max_curve))
    best_lag_samples = best_idx - max_lag
    return {
        "active_1s_frames": int(len(active_idx)),
        "total_1s_frames": int(n_win),
        "max_lag_abs_corr_max_lr": float(max_curve[best_idx]),
        "max_lag_abs_corr_avg_lr": float(np.max(avg_curve)),
        "best_lag_samples": int(best_lag_samples),
        "best_lag_ms": float((best_lag_samples * 1000.0) / sample_rate),
        "zero_lag_abs_proj_v_to_i": float(proj_v_to_i),
        "zero_lag_abs_proj_i_to_v": float(proj_i_to_v),
        "zero_lag_abs_proj": float(zero_lag_abs_proj),
    }


def load_and_align_moisesdb_song(
    zf: zipfile.ZipFile,
    uuid: str,
    *,
    sample_rate: int = RATE,
    segment_frames: int = SEGMENT,
    silent_tail_max_peak: float = 1e-3,
    vocal_bleed_metadata_policy: str = "screen_acoustically",
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Load, BWF-verify, silent-tail-verify, and sum vocal vs instrumental stems for one MoisesDB song."""
    prefix = f"moisesdb/moisesdb_v0.1/{uuid}"
    data_entry = f"{prefix}/data.json"
    try:
        meta = json_bytes = zf.read(data_entry)
        data_json = read_json_bytes(json_bytes)
    except KeyError:
        return None, None, {"uuid": uuid, "status": "skipped", "reason": "missing_data_json"}

    stems = data_json.get("stems", [])
    vocal_tracks: list[tuple[str, str]] = []
    inst_tracks: list[tuple[str, str]] = []
    vocal_has_bleed = 0
    inst_has_bleed = 0

    for stem in stems:
        sname = str(stem.get("stemName", ""))
        for track in stem.get("tracks", []):
            tid = str(track.get("id", ""))
            ext = str(track.get("extension", "wav"))
            hb = track.get("has_bleed")
            if sname == "vocals":
                if hb is None:
                    raise ValueError(f"Null has_bleed flag on vocal track {tid} in {uuid}")
                if hb is True:
                    vocal_has_bleed += 1
                vocal_tracks.append((sname, f"{prefix}/{sname}/{tid}.{ext}"))
            else:
                if hb is True:
                    inst_has_bleed += 1
                inst_tracks.append((sname, f"{prefix}/{sname}/{tid}.{ext}"))

    if not vocal_tracks or not inst_tracks:
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "missing_vocal_or_inst_tracks",
            "vocal_tracks": len(vocal_tracks),
            "inst_tracks": len(inst_tracks),
        }

    if vocal_has_bleed > 0:
        if vocal_bleed_metadata_policy == "assert_zero":
            raise ValueError(f"Vocal stem has_bleed=True in {uuid} ({vocal_has_bleed} track(s))")
        if vocal_bleed_metadata_policy == "exclude":
            return None, None, {
                "uuid": uuid,
                "status": "skipped",
                "reason": "vocal_has_bleed_flag",
                "vocal_has_bleed_tracks": vocal_has_bleed,
                "inst_has_bleed_tracks": inst_has_bleed,
            }

    decoded: list[tuple[bool, np.ndarray, int | None]] = []
    for is_vocal, wav_entry in [
        *[(True, w) for _, w in vocal_tracks],
        *[(False, w) for _, w in inst_tracks],
    ]:
        try:
            raw_bytes = zf.read(wav_entry)
        except KeyError:
            return None, None, {"uuid": uuid, "status": "skipped", "reason": f"missing_wav:{wav_entry}"}
        bext_tref = parse_wav_bext_time_reference(raw_bytes)
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
        if sr != sample_rate or audio.shape[1] != 2 or audio.shape[0] <= 0:
            return None, None, {
                "uuid": uuid,
                "status": "skipped",
                "reason": "invalid_audio_format",
                "sample_rate": int(sr),
                "channels": int(audio.shape[1]) if audio.ndim == 2 else -1,
                "frames": int(audio.shape[0]),
            }
        if not np.isfinite(audio).all():
            return None, None, {"uuid": uuid, "status": "skipped", "reason": "non_finite_samples"}
        decoded.append((is_vocal, audio, bext_tref))

    track_frames = [a.shape[0] for _, a, _ in decoded]
    track_bexts = [b for _, _, b in decoded]
    non_null_bexts = {b for b in track_bexts if b is not None}
    any_missing_bwf = any(b is None for b in track_bexts)

    if len(non_null_bexts) > 1:
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "bwf_start_conflict",
            "bwf_starts": sorted(non_null_bexts),
        }
    if any_missing_bwf and len(set(track_frames)) > 1:
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "missing_bwf_unequal_length",
            "min_frames": min(track_frames),
            "max_frames": max(track_frames),
        }

    common_frames = min(track_frames)
    max_frames = max(track_frames)
    if common_frames < segment_frames:
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "shorter_than_segment",
            "common_frames": int(common_frames),
        }

    max_tail_peak = 0.0
    for _, audio, _ in decoded:
        if audio.shape[0] > common_frames:
            tail_peak = float(np.max(np.abs(audio[common_frames:])))
            if tail_peak > max_tail_peak:
                max_tail_peak = tail_peak

    if max_tail_peak > float(silent_tail_max_peak):
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "audible_tail_mismatch",
            "common_frames": int(common_frames),
            "max_frames": int(max_frames),
            "max_tail_peak": float(max_tail_peak),
        }

    vocal_sum = np.zeros((common_frames, 2), dtype=np.float64)
    inst_sum = np.zeros((common_frames, 2), dtype=np.float64)
    for is_vocal, audio, _ in decoded:
        if is_vocal:
            vocal_sum += audio[:common_frames]
        else:
            inst_sum += audio[:common_frames]

    if not (np.isfinite(vocal_sum).all() and np.isfinite(inst_sum).all()):
        return None, None, {"uuid": uuid, "status": "skipped", "reason": "non_finite_sum"}

    vocal_peak = float(np.max(np.abs(vocal_sum)))
    inst_peak = float(np.max(np.abs(inst_sum)))
    if vocal_peak > 2.0 or inst_peak > 2.0:
        return None, None, {
            "uuid": uuid,
            "status": "skipped",
            "reason": "excessive_stem_peak",
            "vocal_peak": vocal_peak,
            "inst_peak": inst_peak,
        }

    diag = {
        "uuid": uuid,
        "status": "aligned",
        "common_frames": int(common_frames),
        "max_frames": int(max_frames),
        "max_tail_peak": float(max_tail_peak),
        "bwf_starts": sorted(non_null_bexts),
        "any_missing_bwf": bool(any_missing_bwf),
        "vocal_tracks": len(vocal_tracks),
        "inst_tracks": len(inst_tracks),
        "vocal_has_bleed_tracks": int(vocal_has_bleed),
        "inst_has_bleed_tracks": int(inst_has_bleed),
        "vocal_peak": vocal_peak,
        "inst_peak": inst_peak,
    }
    return vocal_sum.T.astype(np.float32), inst_sum.T.astype(np.float32), diag


def read_json_bytes(raw: bytes) -> dict:
    import json

    return json.loads(raw.decode("utf-8"))


def musdb_song_id(folder_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", folder_name.casefold()).strip("_")[:48]
    h8 = hashlib.sha1(folder_name.encode("utf-8")).hexdigest()[:8]
    return f"musdb18hq_{slug}_{h8}"


def load_and_verify_musdb_track(
    arc: RestrictedMusdbArchive,
    folder_name: str,
    *,
    sample_rate: int = RATE,
    segment_frames: int = SEGMENT,
    max_linearity_residual: float = 1e-2,
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Load 5 MUSDB18-HQ train stems, verify 44.1 kHz stereo & linearity, and return (vocals, instrumental)."""
    base = f"train/{folder_name}"
    for stem_file in MUSDB_STEMS:
        if not arc.has_entry(f"{base}/{stem_file}"):
            return None, None, {
                "folder_name": folder_name,
                "status": "skipped",
                "reason": f"missing_stem:{stem_file}",
            }

    stems: dict[str, np.ndarray] = {}
    frame_counts: set[int] = set()
    for stem_file in MUSDB_STEMS:
        raw = arc.read(f"{base}/{stem_file}")
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        if sr != sample_rate or audio.shape[1] != 2 or audio.shape[0] <= 0:
            return None, None, {
                "folder_name": folder_name,
                "status": "skipped",
                "reason": f"invalid_format:{stem_file}",
                "sample_rate": int(sr),
                "channels": int(audio.shape[1]) if audio.ndim == 2 else -1,
                "frames": int(audio.shape[0]),
            }
        if not np.isfinite(audio).all():
            return None, None, {
                "folder_name": folder_name,
                "status": "skipped",
                "reason": f"non_finite:{stem_file}",
            }
        frame_counts.add(int(audio.shape[0]))
        stems[stem_file] = audio

    if len(frame_counts) != 1:
        return None, None, {
            "folder_name": folder_name,
            "status": "skipped",
            "reason": "mismatched_stem_lengths",
            "frame_counts": sorted(frame_counts),
        }

    num_frames = next(iter(frame_counts))
    if num_frames < segment_frames:
        return None, None, {
            "folder_name": folder_name,
            "status": "skipped",
            "reason": "shorter_than_segment",
            "num_frames": int(num_frames),
        }

    vocals = stems["vocals.wav"]
    instrumental = (stems["drums.wav"] + stems["bass.wav"] + stems["other.wav"]).astype(np.float32)
    mixture = stems["mixture.wav"]
    residual = float(np.max(np.abs(mixture - (vocals + instrumental))))

    if not math.isfinite(residual) or residual > float(max_linearity_residual):
        return None, None, {
            "folder_name": folder_name,
            "status": "skipped",
            "reason": "mixture_linearity_exceeded",
            "linearity_residual": float(residual),
        }

    return vocals.T.astype(np.float32), instrumental.T.astype(np.float32), {
        "folder_name": folder_name,
        "status": "included",
        "num_frames": int(num_frames),
        "linearity_residual": float(residual),
    }


def _summarize_bleed_distribution(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0}
    corrs = np.asarray([float(r["max_lag_abs_corr_max_lr"]) for r in rows], dtype=np.float64)
    projs = np.asarray([float(r["zero_lag_abs_proj"]) for r in rows], dtype=np.float64)
    return {
        "count": len(rows),
        "max_lag_abs_corr_max_lr": {
            "median": float(np.median(corrs)),
            "p95": float(np.percentile(corrs, 95)),
            "max": float(np.max(corrs)),
        },
        "zero_lag_abs_proj": {
            "median": float(np.median(projs)),
            "p95": float(np.percentile(projs, 95)),
            "max": float(np.max(projs)),
        },
    }


def _stage_strict_moisesdb_song(
    uuid: str,
    row: dict,
    exp_frames: int,
    dst_npy: Path,
    exp19_cache_dir: Path | None,
    moises_arc: RestrictedArchive | None,
    staging_root: Path,
) -> str:
    """Copy verified strict-60 .npy from Exp19 cache if readable, otherwise stage from moisesdb.zip."""
    if exp19_cache_dir is not None:
        src_npy = exp19_cache_dir / f"{uuid}.npy"
        try:
            if _is_valid_song_npy(src_npy, exp_frames):
                tmp_dst = dst_npy.with_name(f".tmp_copy_{uuid}_{os.getpid()}.npy")
                try:
                    shutil.copyfile(src_npy, tmp_dst)
                    os.replace(tmp_dst, dst_npy)
                finally:
                    if tmp_dst.exists():
                        try:
                            tmp_dst.unlink()
                        except OSError:
                            pass
                return "copied_from_exp19"
        except PermissionError:
            pass
    if moises_arc is None:
        raise RuntimeError(f"Cannot stage strict song {uuid}: Exp19 cache unreadable and MoisesDB archive missing")
    with Shard(staging_root, budget_bytes=4 * GIB) as shard:
        staged = shard.stage(moises_arc, row)
        src_path, staged_frames = shard.songs[uuid]
        if staged_frames != exp_frames or staged["frames"] != exp_frames:
            raise ValueError(f"Frame length mismatch for strict song {uuid}: {staged_frames} != {exp_frames}")
        src_path.replace(dst_npy)
    return "staged_from_moisesdb_zip"


def build_exp21_cache(
    cfg: dict,
    *,
    output_dir: Path | None = None,
    moises_zip_override: Path | None = None,
    musdb_zip_override: Path | None = None,
    roster_override: dict | None = None,
    moises_manifest_override: dict | None = None,
    exp09_elig_override: dict | None = None,
    exp19_cache_dir_override: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Build or idempotently resume the Exp21 multi-dataset training cache and write build report."""
    cb_cfg = cfg["cache_build"]
    data_cfg = cfg["data_exp21"]
    cache_dir = Path(output_dir) if output_dir is not None else Path(cb_cfg["output_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    rms_hop_frames = int(data_cfg.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))
    segment_frames = int(cfg.get("segment_frames", SEGMENT))
    vocal_active_thresh = float(data_cfg.get("vocal_active_rms_threshold", 0.01))
    quiet_top_frac = float(data_cfg.get("quiet_song_top_fraction", 0.25))
    silent_tail_max_peak = float(cb_cfg.get("silent_tail_max_peak", 1e-3))
    bleed_lag_ms = float(cb_cfg.get("bleed_lag_ms", 20.0))
    bleed_corr_thresh = float(cb_cfg.get("bleed_max_lag_corr_threshold", 0.15))
    bleed_proj_thresh = float(cb_cfg.get("bleed_zero_lag_proj_threshold", 0.08))
    bleed_policy = str(cb_cfg.get("vocal_bleed_metadata_policy", "screen_acoustically"))
    musdb_max_res = float(cb_cfg.get("musdb_max_linearity_residual", 1e-2))

    roster = roster_override if roster_override is not None else load_roster()
    moises_manifest = (
        moises_manifest_override
        if moises_manifest_override is not None
        else read_json(REPO_ROOT / cb_cfg["moisesdb_manifest_relpath"])
    )
    exp09_elig = (
        exp09_elig_override
        if exp09_elig_override is not None
        else read_json(REPO_ROOT / cb_cfg["exp09_eligibility_relpath"])
    )
    exp19_cache_dir = (
        Path(exp19_cache_dir_override)
        if exp19_cache_dir_override is not None
        else (REPO_ROOT / cb_cfg["exp19_strict_cache_relpath"])
    )

    blocked_uuids, blocked_artists = extract_blocked_sets(moises_manifest, roster)

    moises_zip_path = resolve_moisesdb_archive(cfg, override=moises_zip_override)
    musdb_zip_path = resolve_musdb_archive(cfg, override=musdb_zip_override)

    existing_songs: dict[str, dict] = {}
    index_path = cache_dir / "cache_index.json"
    if index_path.is_file():
        try:
            old_idx = read_json(index_path)
            if isinstance(old_idx.get("songs"), dict):
                existing_songs = old_idx["songs"]
        except Exception:
            existing_songs = {}

    songs_out: dict[str, dict] = {}
    skipped: list[dict] = []
    strict_bleed_rows: list[dict] = []
    inst_bleed_report_rows: list[dict] = []
    musdb_linearity_residuals: list[float] = []

    def _reuse_or_index(
        npy_path: Path,
        song_id: str,
        artist_key: str,
        num_frames: int,
        dataset_source: str,
        extra_meta: dict | None = None,
    ) -> dict:
        old = existing_songs.get(song_id)
        if (
            isinstance(old, dict)
            and old.get("uuid") == song_id
            and old.get("artist_key") == artist_key
            and old.get("dataset_source") == dataset_source
            and old.get("num_frames") == num_frames
            and old.get("bytes") == npy_path.stat().st_size
            and old.get("rms_hop_frames") == rms_hop_frames
            and isinstance(old.get("has_active_vocals"), bool)
            and isinstance(old.get("vocal_rms_0p5s"), list)
            and len(old["vocal_rms_0p5s"]) == math.ceil(num_frames / rms_hop_frames)
        ):
            return old
        return compute_song_index_entry_exp21(
            npy_path,
            song_id,
            artist_key,
            num_frames,
            dataset_source,
            rms_hop_frames=rms_hop_frames,
            segment_frames=segment_frames,
            vocal_active_rms_threshold=vocal_active_thresh,
            extra_meta=extra_meta,
        )

    # Check disk headroom (only when starting fresh or missing files)
    free_bytes = shutil.disk_usage(cache_dir).free
    if free_bytes < int(1.5 * GIB):
        raise RuntimeError(f"Insufficient free disk space at {cache_dir}: {free_bytes / GIB:.2f} GiB < 1.50 GiB")

    # --- Source A: moisesdb_strict (60 songs) ---
    strict_roster = roster["train"]
    frames_by_uuid = roster["shard_plan"]["frames_by_uuid"]
    staging_root = Path(mkdtemp(prefix=".staging_strict_", dir=cache_dir))
    try:
        with RestrictedArchive(moises_zip_path, strict_roster) as strict_arc:
            for idx, uuid in enumerate(sorted(strict_roster), start=1):
                row = strict_roster[uuid]
                artist_key = assert_not_holdout(
                    uuid,
                    row["artist_key"],
                    blocked_uuids,
                    blocked_artists,
                    context="moisesdb_strict",
                )
                exp_frames = int(frames_by_uuid[uuid])
                npy_path = cache_dir / f"{uuid}.npy"
                if not _is_valid_song_npy(npy_path, exp_frames):
                    mode = _stage_strict_moisesdb_song(
                        uuid,
                        row,
                        exp_frames,
                        npy_path,
                        exp19_cache_dir,
                        strict_arc,
                        staging_root,
                    )
                    if verbose:
                        print(f"[strict {idx}/{len(strict_roster)}] {uuid} ({artist_key}) -> {mode}", flush=True)
                songs_out[uuid] = _reuse_or_index(npy_path, uuid, artist_key, exp_frames, "moisesdb_strict")
                with mapped(npy_path, "r") as mm:
                    v_lr = np.ascontiguousarray(mm[0].T, dtype=np.float32)
                    i_lr = np.ascontiguousarray(mm[1].T, dtype=np.float32)
                bm = compute_acoustic_bleed_metrics(
                    v_lr,
                    i_lr,
                    sample_rate=RATE,
                    lag_ms=bleed_lag_ms,
                    vocal_active_rms_threshold=vocal_active_thresh,
                    quiet_top_fraction=quiet_top_frac,
                )
                strict_bleed_rows.append({"uuid": uuid, "artist_key": artist_key, **bm})
    finally:
        rmtree_force(staging_root)

    strict_bleed_baseline = _summarize_bleed_distribution(strict_bleed_rows)
    if verbose:
        print(f"Strict-60 acoustic bleed baseline: {strict_bleed_baseline}", flush=True)

    # --- Sources B & C: moisesdb_silent_tail (20) & moisesdb_inst_bleed (up to 79) ---
    recs = moises_manifest.get("recordings", [])
    silent_tail_recs = sorted(
        [
            r
            for r in recs
            if r.get("current_split") == "unassigned" and r.get("exclusion_reason") == "recover_silent_tail"
        ],
        key=lambda r: r["track_uuid"],
    )
    inst_bleed_recs = sorted(
        [
            r
            for r in recs
            if r.get("current_split") == "unassigned" and r.get("exclusion_reason") == "review_reported_bleed"
        ],
        key=lambda r: r["track_uuid"],
    )

    exp09_rows = exp09_elig.get("rows", {})
    with zipfile.ZipFile(moises_zip_path, "r") as moises_zf:
        for idx, rec in enumerate(silent_tail_recs, start=1):
            uuid = str(rec["track_uuid"])
            artist_key = assert_not_holdout(
                uuid,
                str(rec.get("artist_identifier") or rec.get("artist", "")),
                blocked_uuids,
                blocked_artists,
                context="moisesdb_silent_tail",
            )
            if exp09_rows and uuid in exp09_rows and exp09_rows[uuid].get("status") != "recover_silent_tail":
                skipped.append(
                    {
                        "dataset_source": "moisesdb_silent_tail",
                        "uuid": uuid,
                        "artist_key": artist_key,
                        "reason": f"exp09_status_mismatch:{exp09_rows[uuid].get('status')}",
                    }
                )
                continue

            npy_path = cache_dir / f"{uuid}.npy"
            if _is_valid_song_npy(npy_path):
                with mapped(npy_path, "r") as mm:
                    n_frames = int(mm.shape[1])
                if n_frames >= segment_frames:
                    songs_out[uuid] = _reuse_or_index(
                        npy_path, uuid, artist_key, n_frames, "moisesdb_silent_tail"
                    )
                    continue

            v_lr, i_lr, diag = load_and_align_moisesdb_song(
                moises_zf,
                uuid,
                sample_rate=RATE,
                segment_frames=segment_frames,
                silent_tail_max_peak=silent_tail_max_peak,
                vocal_bleed_metadata_policy="screen_acoustically",
            )
            if v_lr is None or i_lr is None:
                skipped.append({"dataset_source": "moisesdb_silent_tail", "artist_key": artist_key, **diag})
                if verbose:
                    print(f"[silent_tail {idx}/{len(silent_tail_recs)}] SKIP {uuid}: {diag['reason']}", flush=True)
                continue
            write_song_npy_atomic(npy_path, v_lr, i_lr)
            songs_out[uuid] = _reuse_or_index(
                npy_path, uuid, artist_key, int(v_lr.shape[1]), "moisesdb_silent_tail"
            )
            if verbose:
                print(
                    f"[silent_tail {idx}/{len(silent_tail_recs)}] OK {uuid} ({artist_key}) "
                    f"frames={v_lr.shape[1]} tail_peak={diag['max_tail_peak']:.2e}",
                    flush=True,
                )

        for idx, rec in enumerate(inst_bleed_recs, start=1):
            uuid = str(rec["track_uuid"])
            artist_key = assert_not_holdout(
                uuid,
                str(rec.get("artist_identifier") or rec.get("artist", "")),
                blocked_uuids,
                blocked_artists,
                context="moisesdb_inst_bleed",
            )
            v_lr, i_lr, align_diag = load_and_align_moisesdb_song(
                moises_zf,
                uuid,
                sample_rate=RATE,
                segment_frames=segment_frames,
                silent_tail_max_peak=silent_tail_max_peak,
                vocal_bleed_metadata_policy=bleed_policy,
            )
            if v_lr is None or i_lr is None:
                row_rep = {"dataset_source": "moisesdb_inst_bleed", "artist_key": artist_key, "included": False, **align_diag}
                inst_bleed_report_rows.append(row_rep)
                skipped.append({"dataset_source": "moisesdb_inst_bleed", "artist_key": artist_key, **align_diag})
                if verbose:
                    print(f"[inst_bleed {idx}/{len(inst_bleed_recs)}] SKIP {uuid}: {align_diag['reason']}", flush=True)
                continue

            bm = compute_acoustic_bleed_metrics(
                v_lr,
                i_lr,
                sample_rate=RATE,
                lag_ms=bleed_lag_ms,
                vocal_active_rms_threshold=vocal_active_thresh,
                quiet_top_fraction=quiet_top_frac,
            )
            corr_val = float(bm["max_lag_abs_corr_max_lr"])
            proj_val = float(bm["zero_lag_abs_proj"])
            fail_reasons = []
            if corr_val > bleed_corr_thresh:
                fail_reasons.append(f"max_lag_corr>{bleed_corr_thresh:.2f}({corr_val:.4f})")
            if proj_val > bleed_proj_thresh:
                fail_reasons.append(f"zero_lag_proj>{bleed_proj_thresh:.2f}({proj_val:.4f})")

            included = len(fail_reasons) == 0
            row_rep = {
                "dataset_source": "moisesdb_inst_bleed",
                "uuid": uuid,
                "artist_key": artist_key,
                "included": included,
                "decision": "included" if included else "excluded_acoustic_bleed",
                "fail_reasons": fail_reasons,
                **align_diag,
                **bm,
            }
            inst_bleed_report_rows.append(row_rep)
            if not included:
                skipped.append(
                    {
                        "dataset_source": "moisesdb_inst_bleed",
                        "uuid": uuid,
                        "artist_key": artist_key,
                        "reason": ";".join(fail_reasons),
                        "max_lag_abs_corr_max_lr": corr_val,
                        "zero_lag_abs_proj": proj_val,
                    }
                )
                if verbose:
                    print(
                        f"[inst_bleed {idx}/{len(inst_bleed_recs)}] EXCLUDE {uuid} ({artist_key}): "
                        f"corr={corr_val:.4f} proj={proj_val:.4f}",
                        flush=True,
                    )
                continue

            npy_path = cache_dir / f"{uuid}.npy"
            if not _is_valid_song_npy(npy_path, int(v_lr.shape[1])):
                write_song_npy_atomic(npy_path, v_lr, i_lr)
            songs_out[uuid] = _reuse_or_index(
                npy_path, uuid, artist_key, int(v_lr.shape[1]), "moisesdb_inst_bleed"
            )
            if verbose:
                print(
                    f"[inst_bleed {idx}/{len(inst_bleed_recs)}] OK {uuid} ({artist_key}) "
                    f"corr={corr_val:.4f} proj={proj_val:.4f}",
                    flush=True,
                )

    # --- Source D: musdb18hq_train (100 songs, strictly train/* only) ---
    with RestrictedMusdbArchive(musdb_zip_path) as musdb_arc:
        folders = musdb_arc.train_folders
        for idx, folder_name in enumerate(folders, start=1):
            if " - " not in folder_name:
                raise ValueError(f"MUSDB18-HQ train folder missing ' - ' separator: {folder_name!r}")
            artist_raw = folder_name.split(" - ", 1)[0]
            song_id = musdb_song_id(folder_name)
            artist_key = assert_not_holdout(
                song_id,
                artist_raw,
                blocked_uuids,
                blocked_artists,
                context=f"musdb18hq_train:{folder_name}",
            )
            npy_path = cache_dir / f"{song_id}.npy"
            extra = {"source_track_name": f"train/{folder_name}"}
            if _is_valid_song_npy(npy_path):
                with mapped(npy_path, "r") as mm:
                    n_frames = int(mm.shape[1])
                if n_frames >= segment_frames:
                    songs_out[song_id] = _reuse_or_index(
                        npy_path, song_id, artist_key, n_frames, "musdb18hq_train", extra_meta=extra
                    )
                    continue

            v_lr, i_lr, m_diag = load_and_verify_musdb_track(
                musdb_arc,
                folder_name,
                sample_rate=RATE,
                segment_frames=segment_frames,
                max_linearity_residual=musdb_max_res,
            )
            if v_lr is None or i_lr is None:
                skipped.append({"dataset_source": "musdb18hq_train", "uuid": song_id, "artist_key": artist_key, **m_diag})
                if verbose:
                    print(f"[musdb {idx}/{len(folders)}] SKIP {folder_name}: {m_diag['reason']}", flush=True)
                continue
            musdb_linearity_residuals.append(float(m_diag["linearity_residual"]))
            write_song_npy_atomic(npy_path, v_lr, i_lr)
            songs_out[song_id] = _reuse_or_index(
                npy_path, song_id, artist_key, int(v_lr.shape[1]), "musdb18hq_train", extra_meta=extra
            )
            if verbose:
                print(
                    f"[musdb {idx}/{len(folders)}] OK {song_id} ({artist_key}) "
                    f"res={m_diag['linearity_residual']:.2e} active={songs_out[song_id]['has_active_vocals']}",
                    flush=True,
                )

    index_payload = {
        "schema": 1,
        "sample_rate": RATE,
        "segment_frames": segment_frames,
        "rms_hop_frames": rms_hop_frames,
        "num_songs": len(songs_out),
        "num_artists": len({v["artist_key"] for v in songs_out.values()}),
        "total_frames": sum(int(v["num_frames"]) for v in songs_out.values()),
        "total_bytes": sum(int(v["bytes"]) for v in songs_out.values()),
        "songs": songs_out,
    }
    write_json(index_path, index_payload)

    verified_index = verify_train_cache_exp21(
        cache_dir,
        rms_hop_frames=rms_hop_frames,
        segment_frames=segment_frames,
        blocked_uuids=blocked_uuids,
        blocked_artists=blocked_artists,
    )

    by_source: dict[str, dict] = {}
    for src in ("moisesdb_strict", "moisesdb_silent_tail", "moisesdb_inst_bleed", "musdb18hq_train"):
        sub = [e for e in verified_index["songs"].values() if e["dataset_source"] == src]
        total_f = sum(int(e["num_frames"]) for e in sub)
        by_source[src] = {
            "songs": len(sub),
            "artists": len({e["artist_key"] for e in sub}),
            "hours": float(total_f / RATE / 3600.0),
            "total_frames": int(total_f),
            "total_bytes": sum(int(e["bytes"]) for e in sub),
            "zero_vocal_songs": sum(1 for e in sub if not e["has_active_vocals"]),
        }

    sampling_balance = summarize_dataset_sampling_balance(verified_index["songs"])
    build_report = {
        "generated_utc": utc_now(),
        "cache_dir": str(cache_dir),
        "total_songs": verified_index["num_songs"],
        "total_artists": verified_index["num_artists"],
        "total_hours": float(verified_index["total_frames"] / RATE / 3600.0),
        "total_bytes": verified_index["total_bytes"],
        "by_source": by_source,
        "sampling_weight_shares": sampling_balance,
        "strict60_bleed_baseline": strict_bleed_baseline,
        "moisesdb_inst_bleed_diagnostics": {
            "evaluated": len(inst_bleed_report_rows),
            "included": sum(1 for r in inst_bleed_report_rows if r["included"]),
            "excluded": sum(1 for r in inst_bleed_report_rows if not r["included"]),
            "thresholds": {
                "max_lag_abs_corr_max_lr": bleed_corr_thresh,
                "zero_lag_abs_proj": bleed_proj_thresh,
                "lag_ms": bleed_lag_ms,
                "vocal_bleed_metadata_policy": bleed_policy,
            },
            "rows": inst_bleed_report_rows,
        },
        "musdb18hq_linearity": {
            "checked_newly_staged": len(musdb_linearity_residuals),
            "max_residual": float(max(musdb_linearity_residuals)) if musdb_linearity_residuals else 0.0,
            "threshold": musdb_max_res,
        },
        "skipped": skipped,
    }
    write_json(cache_dir / "cache_build_report.json", build_report)
    return build_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXP21_DIR / "config_exp21.json")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--moisesdb-zip", type=Path, default=None)
    parser.add_argument("--musdb-zip", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    cfg = read_json(args.config)
    report = build_exp21_cache(
        cfg,
        output_dir=args.cache_dir,
        moises_zip_override=args.moisesdb_zip,
        musdb_zip_override=args.musdb_zip,
        verbose=not args.quiet,
    )
    print(
        f"Exp21 cache ready: {report['total_songs']} songs, {report['total_artists']} artists, "
        f"{report['total_hours']:.2f} h at {report['cache_dir']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
