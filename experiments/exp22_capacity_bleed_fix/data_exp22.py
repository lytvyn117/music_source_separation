"""Read-only Exp21 cache reader with widened vocal-to-inst SNR and deterministic vocal timbre augmentations for Exp22."""
import sys

sys.dont_write_bytecode = True

import hashlib
import math
from pathlib import Path
import random

import numpy as np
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

from data_exp21 import (
    DEFAULT_RMS_HOP_FRAMES,
    EPS,
    ArtistBalancedSampler,
    _apply_peak_cap,
    apply_vocal_stereo_aug,
    augment_pure_instrumental,
    compute_song_index_entry_exp21,
    constant_power_pan_gains,
    log_uniform,
    normalize_artist_key,
    open_readonly_train_cache_exp21,
    rmtree_force,
    sample_vocal_crop_offset,
    summarize_dataset_sampling_balance,
    verify_train_cache_exp21,
)
from scratch_model import RATE, SEGMENT

_LOGF_CACHE: dict[tuple[int, int], np.ndarray] = {}


def sample_rng_exp22(seed: int, step: int, item_idx: int) -> random.Random:
    """Derive an isolated deterministic RNG purely from (seed, step, item_idx)."""
    digest = hashlib.sha256(f"exp22:{int(seed)}:{int(step)}:{int(item_idx)}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _fast_rfft_len(min_len: int) -> int:
    """Return smallest 5-smooth (2^a * 3^b) FFT length >= min_len for fast numpy rfft."""
    best = 1
    while best < min_len:
        best *= 2
    p2 = 1
    while p2 < min_len:
        n = p2
        while n < min_len:
            n *= 3
        if n < best:
            best = n
        p2 *= 2
    return best


def _cached_log2_freqs(n_fft: int, sample_rate: int) -> np.ndarray:
    key = (int(n_fft), int(sample_rate))
    cached = _LOGF_CACHE.get(key)
    if cached is None:
        freqs = np.fft.rfftfreq(int(n_fft), d=1.0 / float(sample_rate)).astype(np.float32)
        cached = np.log2(np.maximum(freqs, 20.0) / 1000.0).astype(np.float32)
        _LOGF_CACHE[key] = cached
    return cached


def apply_vocal_eq_aug(
    vocal: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
    sample_rate: int = RATE,
) -> tuple[np.ndarray, dict]:
    """Apply smooth deterministic EQ tilt, mid-bell, or bandpass coloration within +/-6 dB."""
    v = np.ascontiguousarray(vocal, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != 2:
        raise ValueError(f"Expected vocal shape [2, N], got {v.shape}")

    u_eq = rng.random()
    rms_before = math.sqrt(float(np.mean(v.astype(np.float64) ** 2)))
    p_eq = float(cfg_aug.get("vocal_eq_prob", 0.30))
    if rms_before < 1e-6 or u_eq >= p_eq:
        return v, {
            "vocal_eq_applied": False,
            "vocal_eq_mode": "none",
            "vocal_eq_max_abs_db": 0.0,
        }

    max_db = float(cfg_aug.get("vocal_eq_max_db", 6.0))
    u_mode = rng.random()
    n_samples = v.shape[1]
    pad = min(2048, max(0, n_samples - 2))
    vp = np.pad(v, ((0, 0), (pad, pad)), mode="reflect") if pad > 0 else v
    n_fft = _fast_rfft_len(vp.shape[1])
    logf = _cached_log2_freqs(n_fft, sample_rate)

    if u_mode < 0.40:
        mode = "shelf_tilt"
        fc_low = math.log2(rng.uniform(150.0, 400.0) / 1000.0)
        fc_high = math.log2(rng.uniform(2500.0, 7000.0) / 1000.0)
        g_low = rng.uniform(-max_db, max_db)
        g_high = rng.uniform(-max_db, max_db)
        low_curve = 0.5 * (1.0 - np.tanh((logf - fc_low) / 0.85))
        high_curve = 0.5 * (1.0 + np.tanh((logf - fc_high) / 0.85))
        gain_db = g_low * low_curve + g_high * high_curve
    elif u_mode < 0.75:
        mode = "mid_bell"
        fc_mid = math.log2(rng.uniform(500.0, 4000.0) / 1000.0)
        bw_oct = rng.uniform(0.7, 1.6)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        g_mid = sign * rng.uniform(min(1.5, max_db), max_db)
        gain_db = g_mid * np.exp(-0.5 * ((logf - fc_mid) / bw_oct) ** 2)
    else:
        mode = "bandpass_lofi"
        fc_low = math.log2(rng.uniform(220.0, 420.0) / 1000.0)
        fc_high = math.log2(rng.uniform(3200.0, 6500.0) / 1000.0)
        fc_mid = math.log2(rng.uniform(800.0, 2800.0) / 1000.0)
        g_low = -rng.uniform(min(2.5, max_db), max_db)
        g_high = -rng.uniform(min(2.5, max_db), max_db)
        g_mid = rng.uniform(min(1.5, max_db), min(3.5, max_db))
        low_cut = 0.5 * (1.0 - np.tanh((logf - fc_low) / 0.75))
        high_cut = 0.5 * (1.0 + np.tanh((logf - fc_high) / 0.75))
        mid_boost = np.exp(-0.5 * ((logf - fc_mid) / 0.85) ** 2)
        gain_db = g_low * low_cut + g_high * high_cut + g_mid * mid_boost

    gain_db = np.clip(gain_db, -max_db, max_db).astype(np.float32)
    gain_lin = (10.0 ** (gain_db / 20.0)).astype(np.float32)
    spec = np.fft.rfft(vp, n=n_fft, axis=-1)
    v_eq = np.fft.irfft(spec * gain_lin[None, :], n=n_fft, axis=-1)[:, pad : pad + n_samples]

    rms_after = math.sqrt(float(np.mean(v_eq.astype(np.float64) ** 2)))
    if rms_after > 1e-8:
        v_eq = v_eq * (rms_before / rms_after)
    v_eq = np.ascontiguousarray(v_eq, dtype=np.float32)

    return v_eq, {
        "vocal_eq_applied": True,
        "vocal_eq_mode": mode,
        "vocal_eq_max_abs_db": float(np.max(np.abs(gain_db))),
    }


def apply_vocal_saturation_aug(
    vocal: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, dict]:
    """Apply subtle RMS-matched tanh soft-saturation blended at 10-25% wet."""
    v = np.ascontiguousarray(vocal, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != 2:
        raise ValueError(f"Expected vocal shape [2, N], got {v.shape}")

    u_sat = rng.random()
    rms_before = math.sqrt(float(np.mean(v.astype(np.float64) ** 2)))
    p_sat = float(cfg_aug.get("vocal_sat_prob", 0.20))
    if rms_before < 1e-6 or u_sat >= p_sat:
        return v, {
            "vocal_sat_applied": False,
            "vocal_sat_drive": 1.0,
            "vocal_sat_wet": 0.0,
        }

    d_lo, d_hi = cfg_aug.get("vocal_sat_drive_range", (1.2, 2.5))
    w_lo, w_hi = cfg_aug.get("vocal_sat_wet_range", (0.10, 0.25))
    drive = rng.uniform(float(d_lo), float(d_hi))
    wet = rng.uniform(float(w_lo), float(w_hi))

    v_f64 = v.astype(np.float64)
    ref_level = max(2.5 * rms_before, 1e-4)
    sat_raw = ref_level * np.tanh(drive * (v_f64 / ref_level))
    sat_rms = math.sqrt(float(np.mean(sat_raw * sat_raw)))
    if sat_rms > 1e-8:
        sat_raw = sat_raw * (rms_before / sat_rms)
    v_out = ((1.0 - wet) * v_f64 + wet * sat_raw).astype(np.float32)

    return np.ascontiguousarray(v_out, dtype=np.float32), {
        "vocal_sat_applied": True,
        "vocal_sat_drive": float(drive),
        "vocal_sat_wet": float(wet),
    }


def apply_vocal_stereo_aug_exp22(
    vocal: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, dict]:
    """Apply M/S width scaling, subtle chorus/Haas stereo widening on narrow vocals, and pan jitter."""
    v = np.ascontiguousarray(vocal, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != 2:
        raise ValueError(f"Expected vocal shape [2, N], got {v.shape}")

    mid = 0.5 * (v[0].astype(np.float64) + v[1].astype(np.float64))
    side = 0.5 * (v[0].astype(np.float64) - v[1].astype(np.float64))
    mid_rms = math.sqrt(float(np.mean(mid * mid)))
    side_rms = math.sqrt(float(np.mean(side * side)))
    init_side_ratio = side_rms / max(mid_rms, EPS)

    chorus_widened = False
    chorus_delay = 0
    chorus_gain = 0.0
    if (
        mid_rms > 1e-6
        and init_side_ratio < float(cfg_aug.get("vocal_side_scale_min_ratio", 0.05))
        and rng.random() < float(cfg_aug.get("vocal_chorus_widen_prob", 0.20))
    ):
        max_delay = max(16, min(660, v.shape[1] - 1))
        min_delay = min(350, max_delay)
        chorus_delay = rng.randint(min_delay, max_delay)
        chorus_gain = rng.uniform(0.12, 0.22)
        delayed_mid = np.zeros_like(mid)
        delayed_mid[chorus_delay:] = mid[:-chorus_delay]
        side_new = side + chorus_gain * delayed_mid
        v_raw = np.stack([mid + side_new, mid - side_new], axis=0)
        rms_before = math.sqrt(float(np.mean(v.astype(np.float64) ** 2)))
        rms_after = math.sqrt(float(np.mean(v_raw * v_raw)))
        if rms_after > 1e-8:
            v_raw = v_raw * (rms_before / rms_after)
        v = np.ascontiguousarray(v_raw, dtype=np.float32)
        chorus_widened = True

    v, stereo_meta = apply_vocal_stereo_aug(
        v,
        rng,
        {
            **cfg_aug,
            "vocal_side_scale_prob": cfg_aug.get("vocal_side_scale_prob", 0.50),
            "vocal_side_scale_range": cfg_aug.get("vocal_side_scale_range", (0.80, 1.35)),
            "vocal_pan_prob": cfg_aug.get("vocal_pan_prob", 0.45),
            "vocal_pan_max_db": cfg_aug.get("vocal_pan_max_db", 2.0),
        },
    )
    stereo_meta["init_side_ratio"] = float(init_side_ratio)
    stereo_meta["vocal_chorus_widened"] = bool(chorus_widened)
    stereo_meta["vocal_chorus_delay_samples"] = int(chorus_delay)
    stereo_meta["vocal_chorus_side_gain"] = float(chorus_gain)
    return v, stereo_meta


def augment_pure_instrumental_exp22(
    inst: np.ndarray,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Pure-instrumental silence sample wrapper with Exp22 metadata keys."""
    mixture, v, i, meta = augment_pure_instrumental(inst, rng, cfg_aug)
    return mixture, v, i, {
        **meta,
        "vocal_eq_applied": False,
        "vocal_eq_mode": "none",
        "vocal_eq_max_abs_db": 0.0,
        "vocal_sat_applied": False,
        "vocal_sat_drive": 1.0,
        "vocal_sat_wet": 0.0,
        "vocal_chorus_widened": False,
        "vocal_chorus_delay_samples": 0,
        "vocal_chorus_side_gain": 0.0,
    }


def augment_stems_exp22(
    vocal: np.ndarray,
    inst: np.ndarray,
    is_cross_mix: bool,
    rng: random.Random,
    cfg_aug: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Apply stereo-safe timbre + widened SNR augmentations and exact additive mixture reconstruction."""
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

    v, eq_meta = apply_vocal_eq_aug(v, rng, cfg_aug)
    v, sat_meta = apply_vocal_saturation_aug(v, rng, cfg_aug)
    v, stereo_meta = apply_vocal_stereo_aug_exp22(v, rng, cfg_aug)

    ratio_adj = 1.0
    base_scale = 1.0
    if not is_cross_mix:
        g_shared = log_uniform(rng, *cfg_aug.get("paired_shared_gain_range", (0.80, 1.25)))
        g_v_rel = log_uniform(rng, *cfg_aug.get("paired_vocal_rel_gain_range", (0.55, 1.25)))
        v = (v * np.float32(g_shared * g_v_rel)).astype(np.float32)
        i = (i * np.float32(g_shared)).astype(np.float32)
    else:
        rms_v = math.sqrt(float(np.mean(v.astype(np.float64) ** 2)))
        rms_i = math.sqrt(float(np.mean(i.astype(np.float64) ** 2)))
        if rms_v >= 1e-3 and rms_i >= 1e-3:
            ratio = rms_v / rms_i
            r_lo, r_hi = cfg_aug.get("cross_vocal_inst_ratio_bounds", (0.15, 1.40))
            c_lo, c_hi = cfg_aug.get("cross_ratio_clamp_bounds", (0.12, 4.0))
            if ratio < float(r_lo):
                ratio_adj = min(float(c_hi), max(float(c_lo), float(r_lo) / ratio))
            elif ratio > float(r_hi):
                ratio_adj = min(float(c_hi), max(float(c_lo), float(r_hi) / ratio))
            if ratio_adj != 1.0:
                v = (v * np.float32(ratio_adj)).astype(np.float32)

        g_v_rel = log_uniform(rng, *cfg_aug.get("cross_vocal_rel_gain_range", (0.70, 1.35)))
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
        raise ValueError("Non-finite audio sample produced by augment_stems_exp22")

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
        **eq_meta,
        **sat_meta,
        **stereo_meta,
    }


class Exp22DataLoader:
    """O(1) random-access memmap dataloader across read-only Exp21 cache with 3/48.5/48.5 split."""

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

        p_pure = float(self.cfg_data.get("pure_inst_prob", 0.03))
        p_paired = float(self.cfg_data.get("paired_prob", 0.485))
        p_cross = float(self.cfg_data.get("cross_mix_prob", 0.485))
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
            raise ValueError("Exp22DataLoader requires at least one song with has_active_vocals == True")
        self.vocal_donor_sampler = ArtistBalancedSampler(vocal_active_songs)
        self.memmaps: dict[str, np.memmap] = {}

    def __enter__(self) -> "Exp22DataLoader":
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
            raise RuntimeError("Exp22DataLoader must be entered as a context manager before sampling")
        rng = sample_rng_exp22(self.seed, step, item_idx)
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
            mixture, vocal_aug, inst_aug, aug_meta = augment_pure_instrumental_exp22(inst_raw, rng, cfg)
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
        mixture, vocal_aug, inst_aug, aug_meta = augment_stems_exp22(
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
        eq_aug_count = sum(1 for it in items if it["vocal_eq_applied"])
        sat_aug_count = sum(1 for it in items if it["vocal_sat_applied"])
        bs = self.batch_size

        summary = {
            "pure_inst_count": pure_inst_count,
            "paired_count": paired_count,
            "cross_mix_count": cross_mix_count,
            "vocal_active_count": vocal_active_count,
            "vocal_active_branch_count": vocal_active_branch_count,
            "musdb_count": musdb_count,
            "eq_aug_count": eq_aug_count,
            "sat_aug_count": sat_aug_count,
            "status_flags": (
                f"pure_inst={pure_inst_count}/{bs} cross={cross_mix_count}/{bs} "
                f"active={vocal_active_count}/{bs} musdb={musdb_count}/{bs} "
                f"eq={eq_aug_count}/{bs} sat={sat_aug_count}/{bs}"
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
                    "vocal_eq_applied": it["vocal_eq_applied"],
                    "vocal_sat_applied": it["vocal_sat_applied"],
                }
                for it in items
            ],
        }
        return (mix_t, voc_t), summary
