"""Expanded multi-dataset random-access cache reader, artist-balanced & vocal-active sampling, and augmentations for Exp21."""
import sys

sys.dont_write_bytecode = True

from bisect import bisect_right
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import random
import re
import shutil
import stat
import unicodedata

import numpy as np
import torch

EXP21_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21_DIR.parent
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import read_json
from loader import mapped
from scratch_model import SEGMENT

GIB = 1024**3
EPS = 1e-8
DEFAULT_RMS_HOP_FRAMES = 22050  # 0.5 s at 44.1 kHz
DATASET_SOURCES: tuple[str, ...] = (
    "moisesdb_strict",
    "moisesdb_silent_tail",
    "moisesdb_inst_bleed",
    "musdb18hq_train",
)
_FEAT_RE = re.compile(r"\b(?:ft|feat|featuring)\b\.?.*")


def normalize_artist_key(name: str, strip_feat: bool = True) -> str:
    """Normalize an artist name to a lowercase alphanumeric key matching MoisesDB artist_identifier."""
    folded = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").casefold()
    if strip_feat:
        folded = _FEAT_RE.split(folded)[0]
    return re.sub(r"[^a-z0-9]+", "", folded)


def rmtree_force(path: Path) -> None:
    """Recursively remove a directory tree, clearing Windows read-only attributes first."""
    if not path.exists():
        return
    for item in path.rglob("*"):
        try:
            os.chmod(item, stat.S_IREAD | stat.S_IWRITE)
        except OSError:
            pass
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        raise RuntimeError(f"Failed to remove directory tree: {path}")


def _is_valid_song_npy(npy_path: Path, expected_frames: int | None = None) -> bool:
    if not npy_path.is_file():
        return False
    if expected_frames is not None and npy_path.stat().st_size < expected_frames * 16:
        return False
    try:
        with mapped(npy_path, "r") as arr:
            if arr.dtype != np.float32 or arr.ndim != 3 or arr.shape[0] != 2 or arr.shape[2] != 2:
                return False
            if expected_frames is not None:
                return arr.shape[1] == int(expected_frames)
            return arr.shape[1] >= 1
    except Exception:
        return False


def _grid_window_rms(song_entry: dict, segment: int) -> list[float]:
    cache_key = f"_grid_rms_{segment}"
    cached = song_entry.get(cache_key)
    if cached is not None:
        return cached
    hop = int(song_entry["rms_hop_frames"])
    if segment % hop != 0:
        raise ValueError(f"Segment {segment} must be divisible by rms_hop_frames {hop}")
    bins_per_seg = segment // hop
    num_frames = int(song_entry["num_frames"])
    bins = song_entry["vocal_rms_0p5s"]
    n_full_bins = num_frames // hop
    n_grid = n_full_bins - bins_per_seg + 1
    if n_grid < 1:
        raise ValueError(f"Song {song_entry.get('uuid')} too short for grid sampling: {num_frames} < {segment}")
    sq = [float(x) * float(x) for x in bins]
    prefix = [0.0]
    for v in sq:
        prefix.append(prefix[-1] + v)
    grid = [
        math.sqrt(max(0.0, (prefix[k + bins_per_seg] - prefix[k]) / bins_per_seg))
        for k in range(n_grid)
    ]
    song_entry[cache_key] = grid
    return grid


def compute_song_index_entry_exp21(
    npy_path: Path,
    uuid: str,
    artist_key: str,
    expected_frames: int,
    dataset_source: str,
    *,
    rms_hop_frames: int = DEFAULT_RMS_HOP_FRAMES,
    segment_frames: int = SEGMENT,
    vocal_active_rms_threshold: float = 0.01,
    extra_meta: dict | None = None,
) -> dict:
    """Compute overall vocal/inst RMS, side ratio, 0.5 s vocal RMS bins, and has_active_vocals flag."""
    if dataset_source not in DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset_source {dataset_source!r}")
    if not _is_valid_song_npy(npy_path, expected_frames):
        raise ValueError(f"Invalid cached song array at {npy_path} for expected_frames={expected_frames}")
    vocal_sq_sum = 0.0
    inst_sq_sum = 0.0
    mid_sq_sum = 0.0
    side_sq_sum = 0.0
    vocal_rms_bins: list[float] = []

    chunk_frames = rms_hop_frames * 10
    with mapped(npy_path, "r") as refs:
        for chunk_start in range(0, expected_frames, chunk_frames):
            chunk_end = min(chunk_start + chunk_frames, expected_frames)
            v_chunk = refs[0, chunk_start:chunk_end].astype(np.float64, copy=False)
            i_chunk = refs[1, chunk_start:chunk_end].astype(np.float64, copy=False)
            if not (np.isfinite(v_chunk).all() and np.isfinite(i_chunk).all()):
                raise ValueError(f"Non-finite samples detected in cached song {uuid}")

            vocal_sq_sum += float(np.sum(v_chunk * v_chunk))
            inst_sq_sum += float(np.sum(i_chunk * i_chunk))

            mid = 0.5 * (v_chunk[:, 0] + v_chunk[:, 1])
            side = 0.5 * (v_chunk[:, 0] - v_chunk[:, 1])
            mid_sq_sum += float(np.sum(mid * mid))
            side_sq_sum += float(np.sum(side * side))

            n_sub = chunk_end - chunk_start
            for rel_start in range(0, n_sub, rms_hop_frames):
                rel_end = min(rel_start + rms_hop_frames, n_sub)
                win = v_chunk[rel_start:rel_end]
                rms = math.sqrt(float(np.mean(win * win)))
                vocal_rms_bins.append(round(rms, 6))

    vocal_rms_overall = math.sqrt(vocal_sq_sum / (expected_frames * 2))
    inst_rms_overall = math.sqrt(inst_sq_sum / (expected_frames * 2))
    mid_rms = math.sqrt(mid_sq_sum / expected_frames)
    side_rms = math.sqrt(side_sq_sum / expected_frames)
    vocal_side_ratio = side_rms / max(mid_rms, EPS)

    entry = {
        "uuid": uuid,
        "artist_key": artist_key,
        "dataset_source": str(dataset_source),
        "num_frames": int(expected_frames),
        "bytes": int(npy_path.stat().st_size),
        "vocal_rms_overall": float(vocal_rms_overall),
        "inst_rms_overall": float(inst_rms_overall),
        "vocal_side_ratio": float(vocal_side_ratio),
        "rms_hop_frames": int(rms_hop_frames),
        "vocal_rms_0p5s": vocal_rms_bins,
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if v is not None:
                entry[k] = v

    grid = _grid_window_rms(dict(entry), segment_frames)
    active_cnt = sum(1 for r in grid if r >= float(vocal_active_rms_threshold))
    entry["vocal_active_window_count"] = int(active_cnt)
    entry["has_active_vocals"] = bool(active_cnt > 0)
    return entry


def verify_train_cache_exp21(
    cache_dir: Path,
    *,
    rms_hop_frames: int = DEFAULT_RMS_HOP_FRAMES,
    segment_frames: int = SEGMENT,
    blocked_uuids: set[str] | None = None,
    blocked_artists: set[str] | None = None,
) -> dict:
    """Validate Exp21 multi-dataset cache_index.json, .npy headers/bytes, and holdout isolation."""
    cache_dir = Path(cache_dir)
    index_path = cache_dir / "cache_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing cache index: {index_path}")
    index = read_json(index_path)
    if index.get("schema") != 1:
        raise ValueError(f"Unsupported cache_index schema: {index.get('schema')}")
    if int(index.get("rms_hop_frames", -1)) != int(rms_hop_frames):
        raise ValueError(f"Cache rms_hop_frames mismatch: {index.get('rms_hop_frames')} != {rms_hop_frames}")
    if int(index.get("segment_frames", -1)) != int(segment_frames):
        raise ValueError(f"Cache segment_frames mismatch: {index.get('segment_frames')} != {segment_frames}")

    songs = index.get("songs", {})
    if not isinstance(songs, dict) or not songs:
        raise ValueError("Cache index contains no songs")

    has_any_active_vocal = False
    for uuid, entry in songs.items():
        if entry.get("uuid") != uuid:
            raise ValueError(f"UUID mismatch in cache_index for {uuid}")
        artist_key = str(entry.get("artist_key", ""))
        if not artist_key:
            raise ValueError(f"Missing artist_key for {uuid}")
        if blocked_uuids and uuid in blocked_uuids:
            raise ValueError(f"Holdout/blocked UUID found in cache: {uuid}")
        if blocked_artists and (
            artist_key in blocked_artists
            or normalize_artist_key(artist_key, strip_feat=True) in blocked_artists
            or normalize_artist_key(artist_key, strip_feat=False) in blocked_artists
        ):
            raise ValueError(f"Holdout/blocked artist found in cache: {artist_key} ({uuid})")
        src_track = str(entry.get("source_track_name", ""))
        if src_track.casefold().startswith("test/"):
            raise ValueError(f"Forbidden MUSDB18-HQ test track found in cache: {src_track}")

        ds = entry.get("dataset_source")
        if ds not in DATASET_SOURCES:
            raise ValueError(f"Invalid dataset_source {ds!r} for {uuid}")
        if not isinstance(entry.get("has_active_vocals"), bool):
            raise ValueError(f"Missing boolean has_active_vocals for {uuid}")
        if entry["has_active_vocals"]:
            has_any_active_vocal = True

        num_frames = int(entry.get("num_frames", -1))
        if num_frames < segment_frames:
            raise ValueError(f"Song {uuid} shorter than segment_frames: {num_frames} < {segment_frames}")
        if int(entry.get("rms_hop_frames", -1)) != int(rms_hop_frames):
            raise ValueError(f"Hop frame mismatch for {uuid}")

        bins = entry.get("vocal_rms_0p5s")
        exp_bins = math.ceil(num_frames / rms_hop_frames)
        if not isinstance(bins, list) or len(bins) != exp_bins:
            raise ValueError(
                f"Vocal RMS bin count mismatch for {uuid}: {len(bins) if isinstance(bins, list) else None} != {exp_bins}"
            )
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0 for v in bins):
            raise ValueError(f"Invalid vocal RMS bin values for {uuid}")

        npy_path = cache_dir / f"{uuid}.npy"
        if not _is_valid_song_npy(npy_path, num_frames):
            raise ValueError(f"Invalid or missing .npy file for {uuid}: {npy_path}")
        if npy_path.stat().st_size != int(entry.get("bytes", -1)):
            raise ValueError(f"Byte size mismatch for {npy_path}")

    if not has_any_active_vocal:
        raise ValueError("Cache must contain at least one song with has_active_vocals == True")
    return index


def open_readonly_train_cache_exp21(
    cache_dir: Path,
    cfg_data: dict,
    *,
    segment_frames: int = SEGMENT,
    blocked_uuids: set[str] | None = None,
    blocked_artists: set[str] | None = None,
) -> dict:
    """Strictly verify an existing read-only Exp21 training cache without creating or modifying files."""
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Read-only training cache directory not found: {cache_dir}")
    rms_hop_frames = int(cfg_data.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))
    return verify_train_cache_exp21(
        cache_dir,
        rms_hop_frames=rms_hop_frames,
        segment_frames=segment_frames,
        blocked_uuids=blocked_uuids,
        blocked_artists=blocked_artists,
    )


def sample_rng(seed: int, step: int, item_idx: int) -> random.Random:
    """Derive an isolated deterministic RNG purely from (seed, step, item_idx)."""
    digest = hashlib.sha256(f"exp21:{int(seed)}:{int(step)}:{int(item_idx)}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


class ArtistBalancedSampler:
    """Square-root artist-balanced song sampler with uniform selection within each artist."""

    def __init__(self, songs_index: dict[str, dict]):
        if not songs_index:
            raise ValueError("ArtistBalancedSampler requires at least one song")
        by_artist: dict[str, list[str]] = defaultdict(list)
        for uuid, entry in songs_index.items():
            by_artist[str(entry["artist_key"])].append(uuid)
        self.artists = sorted(by_artist)
        self.songs_by_artist = {a: sorted(by_artist[a]) for a in self.artists}
        self.artist_weights = [math.sqrt(len(self.songs_by_artist[a])) for a in self.artists]
        self.total_weight = float(sum(self.artist_weights))
        self.cum_weights: list[float] = []
        running = 0.0
        for w in self.artist_weights:
            running += w
            self.cum_weights.append(running)
        self.artist_probs = {
            a: w / self.total_weight for a, w in zip(self.artists, self.artist_weights)
        }
        self.all_uuids = sorted(songs_index)

    def song_probs(self) -> dict[str, float]:
        """Return exact analytical sampling probability for each song UUID."""
        probs: dict[str, float] = {}
        for artist in self.artists:
            pool = self.songs_by_artist[artist]
            p_song = self.artist_probs[artist] / len(pool)
            for uuid in pool:
                probs[uuid] = p_song
        return probs

    def sample_song(self, rng: random.Random, exclude_uuid: str | None = None) -> str:
        if exclude_uuid is not None and len(self.all_uuids) < 2:
            raise ValueError("Cannot exclude a song when fewer than 2 songs are available")
        while True:
            u = rng.random() * self.total_weight
            a_idx = min(bisect_right(self.cum_weights, u), len(self.artists) - 1)
            pool = self.songs_by_artist[self.artists[a_idx]]
            uuid = pool[rng.randrange(len(pool))]
            if uuid != exclude_uuid:
                return uuid


def window_vocal_rms_at_offset(song_entry: dict, offset: int, segment: int = SEGMENT) -> float:
    """Compute exact 4-second window RMS from piecewise-constant per-hop vocal RMS bins."""
    hop = int(song_entry["rms_hop_frames"])
    num_frames = int(song_entry["num_frames"])
    bins = song_entry["vocal_rms_0p5s"]
    if offset < 0 or offset + segment > num_frames:
        raise ValueError(f"Offset {offset} + {segment} out of bounds for {num_frames}")
    b_start = offset // hop
    b_end = (offset + segment - 1) // hop
    energy_sum = 0.0
    for b in range(b_start, b_end + 1):
        bin_lo = b * hop
        bin_hi = min((b + 1) * hop, num_frames)
        overlap = min(offset + segment, bin_hi) - max(offset, bin_lo)
        if overlap > 0:
            r = float(bins[b])
            energy_sum += overlap * (r * r)
    return math.sqrt(energy_sum / segment)


def sample_vocal_crop_offset(
    song_entry: dict,
    rng: random.Random,
    segment: int = SEGMENT,
    p_vocal_active: float = 0.85,
    rms_threshold: float = 0.01,
    quiet_top_fraction: float = 0.25,
) -> tuple[int, bool, float]:
    """Sample a 4-second crop offset with configurable vocal-active bias and uniform full-song fallback."""
    num_frames = int(song_entry["num_frames"])
    hop = int(song_entry["rms_hop_frames"])
    max_offset = num_frames - segment
    if max_offset < 0:
        raise ValueError(f"Song shorter than segment: {num_frames} < {segment}")

    if p_vocal_active <= 0.0 or rng.random() >= p_vocal_active:
        offset = rng.randrange(max_offset + 1)
        return offset, False, window_vocal_rms_at_offset(song_entry, offset, segment)

    grid_rms = _grid_window_rms(song_entry, segment)
    n_grid = len(grid_rms)
    bins_per_seg = segment // hop
    bins = song_entry["vocal_rms_0p5s"]

    eligible = [k for k, r in enumerate(grid_rms) if r >= rms_threshold]
    if eligible:
        eff_thresh = float(rms_threshold)
    else:
        n_keep = max(1, math.ceil(float(quiet_top_fraction) * n_grid))
        ranked = sorted(range(n_grid), key=lambda idx: (-grid_rms[idx], idx))
        eligible = sorted(ranked[:n_keep])
        eff_thresh = min(grid_rms[idx] for idx in eligible)

    k = eligible[rng.randrange(len(eligible))]
    span = min(hop - 1, max_offset - k * hop)
    if span <= 0:
        max_delta = 0
    else:
        out_r = float(bins[k])
        in_r = float(bins[k + bins_per_seg])
        diff_sq = (in_r * in_r) - (out_r * out_r)
        cur_sq = grid_rms[k] * grid_rms[k]
        thresh_sq = eff_thresh * eff_thresh
        if diff_sq >= 0.0 or cur_sq + (span / segment) * diff_sq >= thresh_sq:
            max_delta = span
        else:
            allowed = int(math.floor(segment * (cur_sq - thresh_sq) / max(-diff_sq, 1e-12)))
            max_delta = min(span, max(0, allowed))
        while max_delta > 0 and window_vocal_rms_at_offset(song_entry, k * hop + max_delta, segment) < eff_thresh:
            max_delta -= 1

    offset = k * hop + (rng.randrange(max_delta + 1) if max_delta > 0 else 0)
    return offset, True, window_vocal_rms_at_offset(song_entry, offset, segment)


def constant_power_pan_gains(delta_db: float) -> tuple[float, float]:
    """Compute constant-power stereo balance gains (g_L, g_R) with 0.5*(g_L^2 + g_R^2) == 1."""
    ratio = 10.0 ** (float(delta_db) / 20.0)
    r_l = math.sqrt(ratio)
    r_r = 1.0 / r_l
    norm = math.sqrt(0.5 * (r_l * r_l + r_r * r_r))
    return r_l / norm, r_r / norm


def log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    lo_f, hi_f = float(lo), float(hi)
    if lo_f <= 0.0 or hi_f < lo_f:
        raise ValueError(f"Invalid log_uniform bounds: [{lo}, {hi}]")
    if lo_f == hi_f:
        return lo_f
    return math.exp(rng.uniform(math.log(lo_f), math.log(hi_f)))


def apply_vocal_stereo_aug(
    vocal: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, dict]:
    """Apply mild Mid/Side width scaling (when stereo) and constant-power stereo pan jitter to vocals."""
    if vocal.ndim != 2 or vocal.shape[0] != 2:
        raise ValueError(f"Expected vocal shape [2, N], got {vocal.shape}")
    v = np.ascontiguousarray(vocal, dtype=np.float32)

    mid = 0.5 * (v[0].astype(np.float64) + v[1].astype(np.float64))
    side = 0.5 * (v[0].astype(np.float64) - v[1].astype(np.float64))
    mid_rms = math.sqrt(float(np.mean(mid * mid)))
    side_rms = math.sqrt(float(np.mean(side * side)))
    init_side_ratio = side_rms / max(mid_rms, EPS)

    side_scaled_applied = False
    side_scale = 1.0
    if (
        mid_rms > 1e-6
        and init_side_ratio >= float(cfg_aug.get("vocal_side_scale_min_ratio", 0.05))
        and rng.random() < float(cfg_aug.get("vocal_side_scale_prob", 0.50))
    ):
        lo, hi = cfg_aug.get("vocal_side_scale_range", (0.85, 1.25))
        side_scale = rng.uniform(float(lo), float(hi))
        side_new = side * side_scale
        v = np.stack([mid + side_new, mid - side_new], axis=0).astype(np.float32)
        side_scaled_applied = True

    pan_applied = False
    pan_db = 0.0
    if rng.random() < float(cfg_aug.get("vocal_pan_prob", 0.40)):
        max_db = float(cfg_aug.get("vocal_pan_max_db", 1.5))
        pan_db = rng.uniform(-max_db, max_db)
        g_l, g_r = constant_power_pan_gains(pan_db)
        v = np.stack([v[0] * np.float32(g_l), v[1] * np.float32(g_r)], axis=0)
        pan_applied = True

    return v, {
        "init_side_ratio": float(init_side_ratio),
        "vocal_side_scaled": side_scaled_applied,
        "vocal_side_scale": float(side_scale),
        "vocal_panned": pan_applied,
        "vocal_pan_db": float(pan_db),
    }


def _apply_peak_cap(
    v: np.ndarray,
    i: np.ndarray,
    peak_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, float]:
    mixture = (v + i).astype(np.float32)
    peak_before = float(np.max(np.abs(mixture)))
    peak_scaled = False
    if peak_before > peak_limit:
        scale = np.float32((peak_limit * (1.0 - 1e-6)) / peak_before)
        v = (v * scale).astype(np.float32)
        i = (i * scale).astype(np.float32)
        mixture = (v + i).astype(np.float32)
        peak_scaled = True
    peak_after = float(np.max(np.abs(mixture)))
    return mixture, v, i, peak_scaled, peak_before, peak_after


def augment_pure_instrumental(
    inst: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Apply stereo-safe augmentations to pure-instrumental silence samples (vocal == 0, mixture == inst)."""
    i = np.ascontiguousarray(inst, dtype=np.float32)
    if i.ndim != 2 or i.shape[0] != 2:
        raise ValueError(f"Expected stereo [2, N] instrumental, got {i.shape}")

    p_swap = float(cfg_aug.get("channel_swap_prob", 0.50))
    p_pol = float(cfg_aug.get("polarity_invert_prob", 0.50))
    i_swap = rng.random() < p_swap
    if i_swap:
        i = i[::-1].copy()
    i_pol = rng.random() < p_pol
    if i_pol:
        i = -i

    g_shared = log_uniform(rng, *cfg_aug.get("pure_inst_gain_range", (0.80, 1.25)))
    i = (i * np.float32(g_shared)).astype(np.float32)

    v = np.zeros_like(i, dtype=np.float32)
    peak_limit = float(cfg_aug.get("peak_limit", 0.99))
    mixture, v, i, peak_scaled, peak_before, peak_after = _apply_peak_cap(v, i, peak_limit)
    linearity_err = float(np.max(np.abs(mixture - (v + i))))
    if not (np.isfinite(mixture).all() and np.isfinite(v).all() and np.isfinite(i).all()):
        raise ValueError("Non-finite audio sample produced by augment_pure_instrumental")

    return mixture, v, i, {
        "is_pure_inst": True,
        "is_paired": False,
        "is_cross_mix": False,
        "vocal_channel_swapped": False,
        "inst_channel_swapped": bool(i_swap),
        "vocal_polarity_inverted": False,
        "inst_polarity_inverted": bool(i_pol),
        "ratio_adj": 1.0,
        "g_v_rel": 0.0,
        "g_shared": float(g_shared),
        "peak_scaled": peak_scaled,
        "peak_before_clip": float(peak_before),
        "peak_after_clip": float(peak_after),
        "max_linearity_err": float(linearity_err),
        "init_side_ratio": 0.0,
        "vocal_side_scaled": False,
        "vocal_side_scale": 1.0,
        "vocal_panned": False,
        "vocal_pan_db": 0.0,
    }


def augment_stems(
    vocal: np.ndarray,
    inst: np.ndarray,
    is_cross_mix: bool,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Apply calibrated stereo-safe FP32 augmentations and exact additive mixture reconstruction."""
    v = np.ascontiguousarray(vocal, dtype=np.float32)
    i = np.ascontiguousarray(inst, dtype=np.float32)
    if v.shape != i.shape or v.ndim != 2 or v.shape[0] != 2:
        raise ValueError(f"Expected stereo [2, N] stems, got vocal={v.shape}, inst={i.shape}")

    p_swap = float(cfg_aug.get("channel_swap_prob", 0.50))
    p_pol = float(cfg_aug.get("polarity_invert_prob", 0.50))

    if not is_cross_mix:
        v_swap = rng.random() < p_swap
        i_swap = v_swap
        if v_swap:
            v = v[::-1].copy()
            i = i[::-1].copy()
        v_pol = rng.random() < p_pol
        i_pol = v_pol
        if v_pol:
            v = -v
            i = -i
    else:
        v_swap = rng.random() < p_swap
        i_swap = rng.random() < p_swap
        if v_swap:
            v = v[::-1].copy()
        if i_swap:
            i = i[::-1].copy()
        v_pol = rng.random() < p_pol
        i_pol = rng.random() < p_pol
        if v_pol:
            v = -v
        if i_pol:
            i = -i

    v, stereo_meta = apply_vocal_stereo_aug(v, rng, cfg_aug)

    ratio_adj = 1.0
    base_scale = 1.0
    if not is_cross_mix:
        g_shared = log_uniform(rng, *cfg_aug.get("paired_shared_gain_range", (0.80, 1.25)))
        g_v_rel = log_uniform(rng, *cfg_aug.get("paired_vocal_rel_gain_range", (0.85, 1.18)))
        v = (v * np.float32(g_shared * g_v_rel)).astype(np.float32)
        i = (i * np.float32(g_shared)).astype(np.float32)
    else:
        rms_v = math.sqrt(float(np.mean(v.astype(np.float64) ** 2)))
        rms_i = math.sqrt(float(np.mean(i.astype(np.float64) ** 2)))
        if rms_v >= 1e-3 and rms_i >= 1e-3:
            ratio = rms_v / rms_i
            r_lo, r_hi = cfg_aug.get("cross_vocal_inst_ratio_bounds", (0.35, 1.40))
            c_lo, c_hi = cfg_aug.get("cross_ratio_clamp_bounds", (0.25, 4.0))
            if ratio < float(r_lo):
                ratio_adj = min(float(c_hi), max(float(c_lo), float(r_lo) / ratio))
            elif ratio > float(r_hi):
                ratio_adj = min(float(c_hi), max(float(c_lo), float(r_hi) / ratio))
            if ratio_adj != 1.0:
                v = (v * np.float32(ratio_adj)).astype(np.float32)

        g_v_rel = log_uniform(rng, *cfg_aug.get("cross_vocal_rel_gain_range", (0.75, 1.33)))
        v = (v * np.float32(g_v_rel)).astype(np.float32)

        mix_pre = v + i
        mix_pre_rms = math.sqrt(float(np.mean(mix_pre.astype(np.float64) ** 2)))
        m_lo, m_hi = cfg_aug.get("cross_mix_rms_bounds", (0.05, 0.20))
        if mix_pre_rms >= 1e-3:
            target_rms = min(float(m_hi), max(float(m_lo), mix_pre_rms))
            base_scale = target_rms / mix_pre_rms

        g_shared = base_scale * log_uniform(rng, *cfg_aug.get("cross_shared_gain_range", (0.80, 1.25)))
        v = (v * np.float32(g_shared)).astype(np.float32)
        i = (i * np.float32(g_shared)).astype(np.float32)

    peak_limit = float(cfg_aug.get("peak_limit", 0.99))
    mixture, v, i, peak_scaled, peak_before, peak_after = _apply_peak_cap(v, i, peak_limit)
    linearity_err = float(np.max(np.abs(mixture - (v + i))))
    if not (np.isfinite(mixture).all() and np.isfinite(v).all() and np.isfinite(i).all()):
        raise ValueError("Non-finite audio sample produced by augment_stems")

    return mixture, v, i, {
        "is_pure_inst": False,
        "is_paired": bool(not is_cross_mix),
        "is_cross_mix": bool(is_cross_mix),
        "vocal_channel_swapped": bool(v_swap),
        "inst_channel_swapped": bool(i_swap),
        "vocal_polarity_inverted": bool(v_pol),
        "inst_polarity_inverted": bool(i_pol),
        "ratio_adj": float(ratio_adj),
        "g_v_rel": float(g_v_rel),
        "g_shared": float(g_shared),
        "peak_scaled": peak_scaled,
        "peak_before_clip": float(peak_before),
        "peak_after_clip": float(peak_after),
        "max_linearity_err": float(linearity_err),
        **stereo_meta,
    }


def summarize_dataset_sampling_balance(songs_index: dict[str, dict]) -> dict:
    """Compute exact analytical ArtistBalancedSampler shares by dataset_source and dataset family."""
    all_sampler = ArtistBalancedSampler(songs_index)
    vocal_songs = {u: s for u, s in songs_index.items() if bool(s.get("has_active_vocals", True))}
    vocal_sampler = ArtistBalancedSampler(vocal_songs)

    def _agg(probs: dict[str, float]) -> dict:
        by_source: dict[str, float] = defaultdict(float)
        by_family: dict[str, float] = defaultdict(float)
        for uuid, p in probs.items():
            src = str(songs_index[uuid]["dataset_source"])
            by_source[src] += p
            fam = "musdb18hq" if src == "musdb18hq_train" else "moisesdb"
            by_family[fam] += p
        return {
            "by_source": {k: float(by_source[k]) for k in sorted(by_source)},
            "by_family": {k: float(by_family[k]) for k in sorted(by_family)},
        }

    return {
        "total_songs": len(songs_index),
        "vocal_active_songs": len(vocal_songs),
        "zero_vocal_songs": len(songs_index) - len(vocal_songs),
        "all_song_sampler": _agg(all_sampler.song_probs()),
        "vocal_donor_sampler": _agg(vocal_sampler.song_probs()),
    }


class Exp21DataLoader:
    """O(1) random-access memmap dataloader across Exp21 multi-dataset cache with 5/47.5/47.5 split."""

    def __init__(
        self,
        cache_dir: Path,
        cache_index: dict,
        seed: int,
        cfg_data: dict,
        *,
        batch_size: int = 4,
        segment: int = SEGMENT,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_index = cache_index
        self.songs = cache_index["songs"]
        self.seed = int(seed)
        self.cfg_data = dict(cfg_data)
        self.batch_size = int(batch_size)
        self.segment = int(segment)

        p_pure = float(self.cfg_data.get("pure_inst_prob", 0.05))
        p_paired = float(self.cfg_data.get("paired_prob", 0.475))
        p_cross = float(self.cfg_data.get("cross_mix_prob", 0.475))
        if abs((p_pure + p_paired + p_cross) - 1.0) > 1e-6:
            raise ValueError(
                f"Sampling probabilities must sum to 1.0, got {p_pure} + {p_paired} + {p_cross}"
            )
        self.p_pure_inst = p_pure
        self.p_paired = p_paired
        self.p_cross_mix = p_cross

        self.artist_sampler = ArtistBalancedSampler(self.songs)
        vocal_active_songs = {
            uuid: entry
            for uuid, entry in self.songs.items()
            if bool(entry.get("has_active_vocals", True))
        }
        if not vocal_active_songs:
            raise ValueError("Exp21DataLoader requires at least one song with has_active_vocals == True")
        self.vocal_donor_sampler = ArtistBalancedSampler(vocal_active_songs)
        self.memmaps: dict[str, np.memmap] = {}

    def __enter__(self) -> "Exp21DataLoader":
        for uuid in sorted(self.songs):
            self.memmaps[uuid] = np.lib.format.open_memmap(self.cache_dir / f"{uuid}.npy", mode="r")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for mm in self.memmaps.values():
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self.memmaps.clear()

    def sample_item(self, step: int, item_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        if not self.memmaps:
            raise RuntimeError("Exp21DataLoader must be entered as a context manager before sampling")
        rng = sample_rng(self.seed, step, item_idx)
        cfg = self.cfg_data
        u_draw = rng.random()

        if u_draw < self.p_pure_inst:
            inst_uuid = self.artist_sampler.sample_song(rng)
            inst_max_off = int(self.songs[inst_uuid]["num_frames"]) - self.segment
            inst_offset = rng.randrange(inst_max_off + 1)
            inst_raw = np.ascontiguousarray(
                self.memmaps[inst_uuid][1, inst_offset : inst_offset + self.segment].T,
                dtype=np.float32,
            )
            mixture, vocal_aug, inst_aug, aug_meta = augment_pure_instrumental(inst_raw, rng, cfg)
            inst_src = str(self.songs[inst_uuid].get("dataset_source", "unknown"))
            item_meta = {
                "sample_mode": "pure_inst",
                "vocal_uuid": None,
                "vocal_artist": None,
                "vocal_dataset_source": None,
                "vocal_offset": -1,
                "inst_uuid": inst_uuid,
                "inst_artist": self.songs[inst_uuid]["artist_key"],
                "inst_dataset_source": inst_src,
                "inst_offset": int(inst_offset),
                "touched_musdb": inst_src == "musdb18hq_train",
                "vocal_active_branch": False,
                "is_vocal_active": False,
                "vocal_win_rms_est": 0.0,
                "raw_vocal_rms": 0.0,
                **aug_meta,
            }
            return mixture, vocal_aug, inst_aug, item_meta

        can_cross = len(self.songs) >= 2
        is_cross_mix = can_cross and (u_draw >= self.p_pure_inst + self.p_paired)

        if not is_cross_mix:
            vocal_uuid = self.artist_sampler.sample_song(rng)
            has_active = bool(self.songs[vocal_uuid].get("has_active_vocals", True))
            p_vocal_active = float(cfg.get("paired_vocal_active_prob", 0.75)) if has_active else 0.0
            vocal_offset, active_branch, vocal_win_rms = sample_vocal_crop_offset(
                self.songs[vocal_uuid],
                rng,
                segment=self.segment,
                p_vocal_active=p_vocal_active,
                rms_threshold=float(cfg.get("vocal_active_rms_threshold", 0.01)),
                quiet_top_fraction=float(cfg.get("quiet_song_top_fraction", 0.25)),
            )
            inst_uuid = vocal_uuid
            inst_offset = vocal_offset
        else:
            vocal_uuid = self.vocal_donor_sampler.sample_song(rng)
            vocal_offset, active_branch, vocal_win_rms = sample_vocal_crop_offset(
                self.songs[vocal_uuid],
                rng,
                segment=self.segment,
                p_vocal_active=float(cfg.get("cross_vocal_active_prob", 0.85)),
                rms_threshold=float(cfg.get("vocal_active_rms_threshold", 0.01)),
                quiet_top_fraction=float(cfg.get("quiet_song_top_fraction", 0.25)),
            )
            inst_uuid = self.artist_sampler.sample_song(rng, exclude_uuid=vocal_uuid)
            inst_max_off = int(self.songs[inst_uuid]["num_frames"]) - self.segment
            inst_offset = rng.randrange(inst_max_off + 1)

        vocal_raw = np.ascontiguousarray(
            self.memmaps[vocal_uuid][0, vocal_offset : vocal_offset + self.segment].T,
            dtype=np.float32,
        )
        raw_vocal_rms = math.sqrt(float(np.mean(vocal_raw.astype(np.float64) ** 2)))
        is_vocal_active = raw_vocal_rms >= float(cfg.get("vocal_active_rms_threshold", 0.01))
        inst_raw = np.ascontiguousarray(
            self.memmaps[inst_uuid][1, inst_offset : inst_offset + self.segment].T,
            dtype=np.float32,
        )
        mixture, vocal_aug, inst_aug, aug_meta = augment_stems(
            vocal_raw,
            inst_raw,
            is_cross_mix,
            rng,
            cfg,
        )
        voc_src = str(self.songs[vocal_uuid].get("dataset_source", "unknown"))
        inst_src = str(self.songs[inst_uuid].get("dataset_source", "unknown"))
        item_meta = {
            "sample_mode": "cross_mix" if is_cross_mix else "paired",
            "vocal_uuid": vocal_uuid,
            "vocal_artist": self.songs[vocal_uuid]["artist_key"],
            "vocal_dataset_source": voc_src,
            "vocal_offset": int(vocal_offset),
            "inst_uuid": inst_uuid,
            "inst_artist": self.songs[inst_uuid]["artist_key"],
            "inst_dataset_source": inst_src,
            "inst_offset": int(inst_offset),
            "touched_musdb": (voc_src == "musdb18hq_train") or (inst_src == "musdb18hq_train"),
            "vocal_active_branch": bool(active_branch),
            "is_vocal_active": bool(is_vocal_active),
            "vocal_win_rms_est": float(vocal_win_rms),
            "raw_vocal_rms": float(raw_vocal_rms),
            **aug_meta,
        }
        return mixture, vocal_aug, inst_aug, item_meta

    def batch(
        self,
        step: int,
        device: torch.device | str | None = "cuda",
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
        mixtures, targets, items = [], [], []
        for item_idx in range(self.batch_size):
            mix, voc, _, meta = self.sample_item(step, item_idx)
            mixtures.append(mix)
            targets.append(voc)
            items.append(meta)

        mix_np = np.stack(mixtures, axis=0)
        voc_np = np.stack(targets, axis=0)
        mix_t = torch.from_numpy(mix_np)
        voc_t = torch.from_numpy(voc_np)
        if device is not None:
            dev = torch.device(device)
            if dev.type == "cuda":
                mix_t = mix_t.cuda(device=dev)
                voc_t = voc_t.cuda(device=dev)
            else:
                mix_t = mix_t.to(dev)
                voc_t = voc_t.to(dev)

        pure_inst_count = sum(1 for it in items if it["is_pure_inst"])
        paired_count = sum(1 for it in items if it["is_paired"])
        cross_mix_count = sum(1 for it in items if it["is_cross_mix"])
        vocal_active_count = sum(1 for it in items if it["is_vocal_active"])
        vocal_active_branch_count = sum(1 for it in items if it["vocal_active_branch"])
        musdb_count = sum(1 for it in items if it["touched_musdb"])
        bs = self.batch_size

        summary = {
            "pure_inst_count": pure_inst_count,
            "paired_count": paired_count,
            "cross_mix_count": cross_mix_count,
            "vocal_active_count": vocal_active_count,
            "vocal_active_branch_count": vocal_active_branch_count,
            "musdb_count": musdb_count,
            "status_flags": (
                f"pure_inst={pure_inst_count}/{bs} cross={cross_mix_count}/{bs} "
                f"active={vocal_active_count}/{bs} musdb={musdb_count}/{bs}"
            ),
            "max_linearity_err": max(it["max_linearity_err"] for it in items),
            "max_mixture_peak": max(it["peak_after_clip"] for it in items),
            "crops": [
                {
                    "sample_mode": it["sample_mode"],
                    "pure_inst": it["is_pure_inst"],
                    "vocal_uuid": it["vocal_uuid"],
                    "vocal_dataset_source": it["vocal_dataset_source"],
                    "vocal_offset": it["vocal_offset"],
                    "inst_uuid": it["inst_uuid"],
                    "inst_dataset_source": it["inst_dataset_source"],
                    "inst_offset": it["inst_offset"],
                    "cross_mix": it["is_cross_mix"],
                    "touched_musdb": it["touched_musdb"],
                    "vocal_active": it["is_vocal_active"],
                    "vocal_active_branch": it["vocal_active_branch"],
                }
                for it in items
            ],
        }
        return (mix_t, voc_t), summary
