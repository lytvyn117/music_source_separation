"""Silence-safe 60-song random-access cache, artist-balanced & vocal-active sampling, and calibrated augmentations for Exp20."""
import sys

sys.dont_write_bytecode = True

from bisect import bisect_right
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import stat
from tempfile import mkdtemp

import numpy as np
import torch

EXP20_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP20_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import read_json, write_json
from data import RestrictedArchive
from loader import RATE, Shard, mapped
from scratch_model import SEGMENT

GIB = 1024**3
EPS = 1e-8
DEFAULT_RMS_HOP_FRAMES = 22050  # 0.5 s at 44.1 kHz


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


def resolve_archive(cfg: dict, roster_subset: dict) -> Path:
    """Locate and verify moisesdb.zip against expected size and first track CRC32."""
    candidates: list[Path] = []
    env_override = os.environ.get("MOISESDB_ARCHIVE")
    if env_override:
        candidates.append(Path(env_override))
    for item in cfg.get("moisesdb_archive_candidates", []):
        candidates.append(Path(item))
    expected_bytes = int(cfg["expected_archive_bytes"])
    for cand in candidates:
        if cand.is_file():
            if cand.stat().st_size != expected_bytes:
                raise ValueError(
                    f"Archive size mismatch at {cand}: {cand.stat().st_size} != {expected_bytes}"
                )
            with RestrictedArchive(cand, roster_subset) as arc:
                first_song = next(iter(roster_subset.values()))
                t0 = first_song["tracks"][0]
                info = arc.getinfo(t0["wav"])
                if info.file_size != t0["bytes"] or f"{info.CRC:08x}" != t0["crc32"]:
                    raise ValueError(f"Archive header mismatch for {t0['wav']} in {cand}")
            return cand
    raise FileNotFoundError(f"MoisesDB archive not found in candidates: {[str(c) for c in candidates]}")


def _is_valid_song_npy(npy_path: Path, expected_frames: int) -> bool:
    if not npy_path.is_file():
        return False
    if npy_path.stat().st_size < expected_frames * 16:
        return False
    try:
        with mapped(npy_path, "r") as arr:
            return arr.shape == (2, expected_frames, 2) and arr.dtype == np.float32
    except Exception:
        return False


def compute_song_index_entry(
    npy_path: Path,
    uuid: str,
    artist_key: str,
    expected_frames: int,
    rms_hop_frames: int = DEFAULT_RMS_HOP_FRAMES,
) -> dict:
    """Compute overall vocal/inst RMS, vocal side ratio, and 0.5 s vocal RMS array from cached .npy."""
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

    return {
        "uuid": uuid,
        "artist_key": artist_key,
        "num_frames": int(expected_frames),
        "bytes": int(npy_path.stat().st_size),
        "vocal_rms_overall": float(vocal_rms_overall),
        "inst_rms_overall": float(inst_rms_overall),
        "vocal_side_ratio": float(vocal_side_ratio),
        "rms_hop_frames": int(rms_hop_frames),
        "vocal_rms_0p5s": vocal_rms_bins,
    }


def verify_train_cache(
    cache_dir: Path,
    expected_songs: dict,
    frames_by_uuid: dict[str, int],
    *,
    rms_hop_frames: int = DEFAULT_RMS_HOP_FRAMES,
    segment_frames: int = SEGMENT,
) -> dict:
    """Validate cache_index.json and all per-song random-access .npy files."""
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
    if songs.keys() != expected_songs.keys():
        raise ValueError("Cached song UUIDs do not match expected roster")

    for uuid, row in expected_songs.items():
        entry = songs[uuid]
        exp_frames = int(frames_by_uuid[uuid])
        if exp_frames < segment_frames:
            raise ValueError(f"Song {uuid} shorter than segment_frames: {exp_frames} < {segment_frames}")
        if entry.get("uuid") != uuid or entry.get("artist_key") != row["artist_key"]:
            raise ValueError(f"Metadata mismatch in cache_index for {uuid}")
        if int(entry.get("num_frames", -1)) != exp_frames:
            raise ValueError(f"Frame count mismatch in cache_index for {uuid}")
        if int(entry.get("rms_hop_frames", -1)) != int(rms_hop_frames):
            raise ValueError(f"Hop frame mismatch for {uuid}")
        bins = entry.get("vocal_rms_0p5s")
        exp_bins = math.ceil(exp_frames / rms_hop_frames)
        if not isinstance(bins, list) or len(bins) != exp_bins:
            raise ValueError(
                f"Vocal RMS bin count mismatch for {uuid}: {len(bins) if isinstance(bins, list) else None} != {exp_bins}"
            )
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0 for v in bins):
            raise ValueError(f"Invalid vocal RMS bin values for {uuid}")
        npy_path = cache_dir / f"{uuid}.npy"
        if not _is_valid_song_npy(npy_path, exp_frames):
            raise ValueError(f"Invalid or missing .npy file for {uuid}: {npy_path}")
        if npy_path.stat().st_size != int(entry.get("bytes", -1)):
            raise ValueError(f"Byte size mismatch for {npy_path}")
    return index


def open_readonly_train_cache(
    cache_dir: Path,
    expected_songs: dict,
    frames_by_uuid: dict[str, int],
    cfg_data: dict,
) -> dict:
    """Strictly verify an existing read-only training cache without creating or modifying files."""
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Read-only training cache directory not found: {cache_dir}")
    rms_hop_frames = int(cfg_data.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))
    return verify_train_cache(
        cache_dir,
        expected_songs,
        frames_by_uuid,
        rms_hop_frames=rms_hop_frames,
        segment_frames=SEGMENT,
    )


def prepare_train_cache(
    archive_path: Path,
    cache_dir: Path,
    expected_songs: dict,
    frames_by_uuid: dict[str, int],
    cfg_data: dict,
    *,
    verbose: bool = True,
) -> dict:
    """Stage training songs into uncompressed random-access float32 .npy files (used for temp smoke cache)."""
    rms_hop_frames = int(cfg_data.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))
    cache_dir = Path(cache_dir)
    if cache_dir.is_dir() and (cache_dir / "cache_index.json").is_file():
        try:
            return verify_train_cache(
                cache_dir,
                expected_songs,
                frames_by_uuid,
                rms_hop_frames=rms_hop_frames,
                segment_frames=SEGMENT,
            )
        except Exception:
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    remaining_bytes = 0
    for uuid in expected_songs:
        exp_frames = int(frames_by_uuid[uuid])
        if not _is_valid_song_npy(cache_dir / f"{uuid}.npy", exp_frames):
            remaining_bytes += exp_frames * 16 + 128

    required_free_bytes = remaining_bytes + int(1.5 * GIB)
    free_bytes = shutil.disk_usage(cache_dir).free
    if free_bytes < required_free_bytes:
        raise RuntimeError(
            f"Insufficient free disk space at {cache_dir}: "
            f"{free_bytes / GIB:.2f} GiB free < {required_free_bytes / GIB:.2f} GiB required"
        )

    existing_songs: dict[str, dict] = {}
    index_path = cache_dir / "cache_index.json"
    if index_path.is_file():
        try:
            old = read_json(index_path)
            if isinstance(old.get("songs"), dict):
                existing_songs = old["songs"]
        except Exception:
            existing_songs = {}

    songs_out: dict[str, dict] = {}
    staging_root = Path(mkdtemp(prefix=".staging_", dir=cache_dir))
    try:
        with RestrictedArchive(archive_path, expected_songs) as arc:
            ordered_uuids = sorted(expected_songs)
            for idx, uuid in enumerate(ordered_uuids, start=1):
                row = expected_songs[uuid]
                exp_frames = int(frames_by_uuid[uuid])
                npy_path = cache_dir / f"{uuid}.npy"

                if not _is_valid_song_npy(npy_path, exp_frames):
                    with Shard(staging_root, budget_bytes=4 * GIB) as shard:
                        staged = shard.stage(arc, row)
                        src_path, staged_frames = shard.songs[uuid]
                        if staged_frames != exp_frames or staged["frames"] != exp_frames:
                            raise ValueError(f"Frame length mismatch for {uuid}: {staged_frames} != {exp_frames}")
                        src_path.replace(npy_path)
                    if verbose:
                        print(f"[{idx}/{len(ordered_uuids)}] Staged {uuid} ({row['artist_key']})", flush=True)

                cached_entry = existing_songs.get(uuid)
                valid_cached_entry = (
                    isinstance(cached_entry, dict)
                    and cached_entry.get("uuid") == uuid
                    and cached_entry.get("artist_key") == row["artist_key"]
                    and cached_entry.get("num_frames") == exp_frames
                    and cached_entry.get("bytes") == npy_path.stat().st_size
                    and cached_entry.get("rms_hop_frames") == rms_hop_frames
                    and isinstance(cached_entry.get("vocal_rms_0p5s"), list)
                    and len(cached_entry["vocal_rms_0p5s"]) == math.ceil(exp_frames / rms_hop_frames)
                )
                if valid_cached_entry:
                    songs_out[uuid] = cached_entry
                else:
                    songs_out[uuid] = compute_song_index_entry(
                        npy_path,
                        uuid,
                        row["artist_key"],
                        exp_frames,
                        rms_hop_frames=rms_hop_frames,
                    )
                    if verbose:
                        print(
                            f"[{idx}/{len(ordered_uuids)}] Indexed {uuid} "
                            f"(vocal_rms={songs_out[uuid]['vocal_rms_overall']:.4f}, "
                            f"side_ratio={songs_out[uuid]['vocal_side_ratio']:.3f})",
                            flush=True,
                        )
    finally:
        rmtree_force(staging_root)

    index_payload = {
        "schema": 1,
        "sample_rate": RATE,
        "segment_frames": SEGMENT,
        "rms_hop_frames": rms_hop_frames,
        "num_songs": len(songs_out),
        "num_artists": len({v["artist_key"] for v in songs_out.values()}),
        "total_frames": sum(int(v["num_frames"]) for v in songs_out.values()),
        "total_bytes": sum(int(v["bytes"]) for v in songs_out.values()),
        "songs": songs_out,
    }
    write_json(index_path, index_payload)
    return verify_train_cache(
        cache_dir,
        expected_songs,
        frames_by_uuid,
        rms_hop_frames=rms_hop_frames,
        segment_frames=SEGMENT,
    )


def sample_rng(seed: int, step: int, item_idx: int) -> random.Random:
    """Derive an isolated deterministic RNG purely from (seed, step, item_idx)."""
    digest = hashlib.sha256(f"exp20:{int(seed)}:{int(step)}:{int(item_idx)}".encode("utf-8")).digest()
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

    if rng.random() >= p_vocal_active:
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


class Exp20DataLoader:
    """O(1) random-access memmap dataloader across all cached songs with 10% pure-instrumental silence samples."""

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
        self.artist_sampler = ArtistBalancedSampler(self.songs)
        self.memmaps: dict[str, np.memmap] = {}

    def __enter__(self) -> "Exp20DataLoader":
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
            raise RuntimeError("Exp20DataLoader must be entered as a context manager before sampling")
        rng = sample_rng(self.seed, step, item_idx)
        cfg = self.cfg_data

        p_pure_inst = float(cfg.get("pure_inst_prob", 0.10))
        if rng.random() < p_pure_inst:
            inst_uuid = self.artist_sampler.sample_song(rng)
            inst_max_off = int(self.songs[inst_uuid]["num_frames"]) - self.segment
            inst_offset = rng.randrange(inst_max_off + 1)
            inst_raw = np.ascontiguousarray(
                self.memmaps[inst_uuid][1, inst_offset : inst_offset + self.segment].T,
                dtype=np.float32,
            )
            mixture, vocal_aug, inst_aug, aug_meta = augment_pure_instrumental(inst_raw, rng, cfg)
            item_meta = {
                "sample_mode": "pure_inst",
                "vocal_uuid": None,
                "vocal_artist": None,
                "vocal_offset": -1,
                "inst_uuid": inst_uuid,
                "inst_artist": self.songs[inst_uuid]["artist_key"],
                "inst_offset": int(inst_offset),
                "vocal_active_branch": False,
                "is_vocal_active": False,
                "vocal_win_rms_est": 0.0,
                "raw_vocal_rms": 0.0,
                **aug_meta,
            }
            return mixture, vocal_aug, inst_aug, item_meta

        can_cross = len(self.songs) >= 2
        p_cross = float(cfg.get("cross_mix_prob_given_vocal", 0.50))
        is_cross_mix = can_cross and (rng.random() < p_cross)
        p_vocal_active = (
            float(cfg.get("cross_vocal_active_prob", 0.85))
            if is_cross_mix
            else float(cfg.get("paired_vocal_active_prob", 0.75))
        )

        vocal_uuid = self.artist_sampler.sample_song(rng)
        vocal_offset, active_branch, vocal_win_rms = sample_vocal_crop_offset(
            self.songs[vocal_uuid],
            rng,
            segment=self.segment,
            p_vocal_active=p_vocal_active,
            rms_threshold=float(cfg.get("vocal_active_rms_threshold", 0.01)),
            quiet_top_fraction=float(cfg.get("quiet_song_top_fraction", 0.25)),
        )
        vocal_raw = np.ascontiguousarray(
            self.memmaps[vocal_uuid][0, vocal_offset : vocal_offset + self.segment].T,
            dtype=np.float32,
        )
        raw_vocal_rms = math.sqrt(float(np.mean(vocal_raw.astype(np.float64) ** 2)))
        is_vocal_active = raw_vocal_rms >= float(cfg.get("vocal_active_rms_threshold", 0.01))

        if not is_cross_mix:
            inst_uuid = vocal_uuid
            inst_offset = vocal_offset
        else:
            inst_uuid = self.artist_sampler.sample_song(rng, exclude_uuid=vocal_uuid)
            inst_max_off = int(self.songs[inst_uuid]["num_frames"]) - self.segment
            inst_offset = rng.randrange(inst_max_off + 1)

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
        item_meta = {
            "sample_mode": "cross_mix" if is_cross_mix else "paired",
            "vocal_uuid": vocal_uuid,
            "vocal_artist": self.songs[vocal_uuid]["artist_key"],
            "vocal_offset": int(vocal_offset),
            "inst_uuid": inst_uuid,
            "inst_artist": self.songs[inst_uuid]["artist_key"],
            "inst_offset": int(inst_offset),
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
        bs = self.batch_size

        summary = {
            "pure_inst_count": pure_inst_count,
            "paired_count": paired_count,
            "cross_mix_count": cross_mix_count,
            "vocal_active_count": vocal_active_count,
            "vocal_active_branch_count": vocal_active_branch_count,
            "status_flags": f"pure_inst={pure_inst_count}/{bs} cross={cross_mix_count}/{bs} active={vocal_active_count}/{bs}",
            "max_linearity_err": max(it["max_linearity_err"] for it in items),
            "max_mixture_peak": max(it["peak_after_clip"] for it in items),
            "crops": [
                {
                    "sample_mode": it["sample_mode"],
                    "pure_inst": it["is_pure_inst"],
                    "vocal_uuid": it["vocal_uuid"],
                    "vocal_offset": it["vocal_offset"],
                    "inst_uuid": it["inst_uuid"],
                    "inst_offset": it["inst_offset"],
                    "cross_mix": it["is_cross_mix"],
                    "vocal_active": it["is_vocal_active"],
                    "vocal_active_branch": it["vocal_active_branch"],
                }
                for it in items
            ],
        }
        return (mix_t, voc_t), summary
