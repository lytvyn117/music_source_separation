"""Extended FP64/FP32 forensic metrics, mask extraction, stereo profiles, and exact artist tests for Exp15."""
import sys

sys.dont_write_bytecode = True

from collections import defaultdict
import itertools
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

EXP15_DIR = Path(__file__).resolve().parent
EXP10_DIR = EXP15_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
for _p in (str(EXP15_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metrics import compute_framewise_metrics, compute_leakage_diagnostics, compute_sdr
from scratch_model import BANDS, HOP, N_FFT, RATE
from seal import BACKENDS
from validation import METRICS

BAND_GROUPS = (
    {"index": 0, "name": "group_0_sub_bass_low_mid", "band_start": 0, "band_end": 24, "bin_start": 0, "bin_end": 48},
    {"index": 1, "name": "group_1_mid_1k_2k", "band_start": 24, "band_end": 36, "bin_start": 48, "bin_end": 96},
    {"index": 2, "name": "group_2_upper_mid_2k_4k", "band_start": 36, "band_end": 44, "bin_start": 96, "bin_end": 192},
    {"index": 3, "name": "group_3_presence_4k_8k", "band_start": 44, "band_end": 52, "bin_start": 192, "bin_end": 384},
    {"index": 4, "name": "group_4_air_8k_16k", "band_start": 52, "band_end": 60, "bin_start": 384, "bin_end": 768},
    {"index": 5, "name": "group_5_ultrasonic_16k_22k", "band_start": 60, "band_end": 62, "bin_start": 768, "bin_end": 1025},
)

PJ_BIN_LABELS = (
    "(-inf, -0.20]",
    "(-0.20, -0.05]",
    "(-0.05, 0.0]",
    "(0.0, 0.05]",
    "(0.05, 0.10]",
    "(0.10, 0.20]",
    "(0.20, 0.40]",
    "(0.40, +inf)",
)


def _as_stereo_fp64(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 2 and out.shape[0] != 2 and out.shape[1] == 2:
        out = out.T
    if out.ndim != 2 or out.shape[0] != 2:
        raise ValueError(f"Expected stereo waveform [2, N] for {name}, got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite samples in {name}")
    return np.ascontiguousarray(out, dtype=np.float64)


def _as_batch_stereo_tensor(arr: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        t = arr.detach().float()
    else:
        t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    if t.ndim == 2:
        if t.shape[0] != 2 and t.shape[1] == 2:
            t = t.T
        t = t.unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[1] != 2 and t.shape[2] == 2:
            t = t.transpose(1, 2)
    else:
        raise ValueError(f"Expected [2, N] or [B, 2, N] tensor, got {tuple(t.shape)}")
    if t.shape[1] != 2:
        raise ValueError(f"Expected 2 stereo channels, got {tuple(t.shape)}")
    if device is not None:
        t = t.to(device)
    if not bool(torch.isfinite(t).all()):
        raise ValueError("Non-finite input samples")
    return t


def _stft_fp32(wave: torch.Tensor) -> torch.Tensor:
    with torch.autocast(wave.device.type, enabled=False):
        w32 = wave.float()
        window = torch.hann_window(N_FFT, dtype=torch.float32, device=w32.device)
        z = torch.stft(
            w32.flatten(0, 1),
            n_fft=N_FFT,
            hop_length=HOP,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return z.unflatten(0, (w32.shape[0], w32.shape[1]))


def _istft_fp32(spec: torch.Tensor, length: int) -> torch.Tensor:
    with torch.autocast(spec.device.type, enabled=False):
        z32 = spec.to(torch.complex64)
        window = torch.hann_window(N_FFT, dtype=torch.float32, device=z32.device)
        wave = torch.istft(
            z32.flatten(0, 1),
            n_fft=N_FFT,
            hop_length=HOP,
            window=window,
            center=True,
            length=length,
        )
        return wave.unflatten(0, (z32.shape[0], z32.shape[1]))


def extract_prediction_and_mask(model: torch.nn.Module, x: torch.Tensor) -> dict:
    """Read-only mask extraction via temporary forward hooks on model.readout without altering Separator."""
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[-1] <= N_FFT // 2:
        raise ValueError(f"Expected [B, 2, samples] with > {N_FFT // 2} samples, got {tuple(x.shape)}")

    captured: list[torch.Tensor | None] = [None] * len(BANDS)
    handles = []

    def _make_hook(idx: int):
        def _hook(_mod, _inp, out):
            captured[idx] = out
        return _hook

    try:
        for idx, head in enumerate(model.readout):
            handles.append(head.register_forward_hook(_make_hook(idx)))
        vocals, instrumental = model(x)
    finally:
        for handle in handles:
            handle.remove()

    if any(item is None for item in captured):
        raise RuntimeError("Forward hooks did not capture all 62 readout heads")

    raw = torch.cat(
        [out.unflatten(-1, (band, 2, 2)) for out, band in zip(captured, BANDS)],
        dim=2,
    )
    with torch.autocast(x.device.type, enabled=False):
        parts = raw.float()
        parts = parts * (2.0 * torch.rsqrt(16.0 + parts.square().sum(dim=-1, keepdim=True)))
        mask = torch.view_as_complex(parts.contiguous()).permute(0, 3, 2, 1)
        z_mix = model.spectrum(x)
        vocals_reconstructed = model.waveform(mask * z_mix, x.shape[-1])
        recon_max_abs = float((vocals_reconstructed - vocals.float()).abs().max().item())

    return {
        "vocals": vocals,
        "instrumental": instrumental,
        "mask": mask,
        "vocals_reconstructed": vocals_reconstructed,
        "reconstruction_max_abs_error": recon_max_abs,
    }


def active_inactive_side_metrics(
    vocals_ref: np.ndarray | torch.Tensor,
    vocals_pred: np.ndarray | torch.Tensor,
    sample_rate: int = RATE,
    thresholds_dbfs: tuple[float, ...] = (-45.0, -55.0, -80.0),
    eps: float = 1e-8,
) -> dict:
    """Partition full 1-second frames by vocal RMS and compute active vs inactive Side metrics in FP64."""
    ref = _as_stereo_fp64(vocals_ref, "vocals_ref")
    pred = _as_stereo_fp64(vocals_pred, "vocals_pred")
    if ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: ref {ref.shape} != pred {pred.shape}")

    n_samples = ref.shape[1]
    ref_side = 0.5 * (ref[0] - ref[1])
    pred_side = 0.5 * (pred[0] - pred[1])
    err_side = ref_side - pred_side

    full_ref_power = float(np.dot(ref_side, ref_side))
    full_err_power = float(np.dot(err_side, err_side))
    full_v_side_sdr_db = (
        float(10.0 * math.log10((full_ref_power + eps) / (full_err_power + eps)))
        if full_ref_power >= eps
        else float("nan")
    )

    n_frames = n_samples // sample_rate
    framed_samples = n_frames * sample_rate
    if n_frames == 0:
        empty_thresholds = {f"{float(th):.1f}": 0.0 for th in thresholds_dbfs}
        empty_detail = {
            f"{float(th):.1f}": {
                "threshold_dbfs": float(th),
                "inactive_frames": 0,
                "inactive_frame_fraction": 0.0,
                "inactive_side_error_energy": 0.0,
                "inactive_side_error_fraction": 0.0,
                "inactive_pred_side_rms": 0.0,
            }
            for th in thresholds_dbfs
        }
        return {
            "total_samples": int(n_samples),
            "framed_samples": 0,
            "total_1s_frames": 0,
            "active_1s_frames": 0,
            "inactive_1s_frames": 0,
            "full_v_side_sdr_db": full_v_side_sdr_db,
            "active_only_v_side_sdr_db": float("nan"),
            "inactive_side_error_fraction": 0.0,
            "active_side_error_fraction": 0.0,
            "inactive_pred_side_rms": 0.0,
            "active_sample_fraction": 0.0,
            "framed_side_error_energy": 0.0,
            "active_side_error_energy": 0.0,
            "inactive_side_error_energy": 0.0,
            "inactive_frame_fractions": empty_thresholds,
            "inactive_by_threshold": empty_detail,
            "dbfs_shell_fractions": {
                "below_-80_dbfs": 0.0,
                "between_-80_and_-55_dbfs": 0.0,
                "between_-55_and_-45_dbfs": 0.0,
                "active_at_or_above_-45_dbfs": 0.0,
            },
        }

    ref_frames = ref[:, :framed_samples].reshape(2, n_frames, sample_rate)
    frame_rms = np.sqrt(np.mean(ref_frames ** 2, axis=(0, 2)))

    err_side_frames = err_side[:framed_samples].reshape(n_frames, sample_rate)
    ref_side_frames = ref_side[:framed_samples].reshape(n_frames, sample_rate)
    pred_side_frames = pred_side[:framed_samples].reshape(n_frames, sample_rate)

    frame_err_energy = np.sum(err_side_frames ** 2, axis=1)
    frame_ref_energy = np.sum(ref_side_frames ** 2, axis=1)
    frame_pred_energy = np.sum(pred_side_frames ** 2, axis=1)
    framed_side_error_energy = float(np.sum(frame_err_energy))

    gate_45 = 10.0 ** (-45.0 / 20.0)
    active_mask = frame_rms >= gate_45
    inactive_mask = ~active_mask

    active_count = int(np.sum(active_mask))
    inactive_count = int(np.sum(inactive_mask))
    active_side_error_energy = float(np.sum(frame_err_energy[active_mask]))
    inactive_side_error_energy = float(np.sum(frame_err_energy[inactive_mask]))
    active_ref_power = float(np.sum(frame_ref_energy[active_mask]))

    if framed_side_error_energy > 0.0:
        inactive_side_error_fraction = float(inactive_side_error_energy / framed_side_error_energy)
        active_side_error_fraction = float(active_side_error_energy / framed_side_error_energy)
    else:
        inactive_side_error_fraction = 0.0
        active_side_error_fraction = 0.0

    active_only_v_side_sdr_db = (
        float(10.0 * math.log10((active_ref_power + eps) / (active_side_error_energy + eps)))
        if (active_count > 0 and active_ref_power >= eps)
        else float("nan")
    )
    inactive_pred_side_rms = (
        float(np.sqrt(np.sum(frame_pred_energy[inactive_mask]) / (inactive_count * sample_rate)))
        if inactive_count > 0
        else 0.0
    )

    inactive_frame_fractions: dict[str, float] = {}
    inactive_by_threshold: dict[str, dict] = {}
    for th in thresholds_dbfs:
        key = f"{float(th):.1f}"
        th_lin = 10.0 ** (float(th) / 20.0)
        th_mask = frame_rms < th_lin
        th_count = int(np.sum(th_mask))
        th_err = float(np.sum(frame_err_energy[th_mask]))
        th_err_frac = float(th_err / framed_side_error_energy) if framed_side_error_energy > 0.0 else 0.0
        th_pred_rms = (
            float(np.sqrt(np.sum(frame_pred_energy[th_mask]) / (th_count * sample_rate)))
            if th_count > 0
            else 0.0
        )
        inactive_frame_fractions[key] = float(th_count / n_frames)
        inactive_by_threshold[key] = {
            "threshold_dbfs": float(th),
            "inactive_frames": th_count,
            "inactive_frame_fraction": float(th_count / n_frames),
            "inactive_side_error_energy": th_err,
            "inactive_side_error_fraction": th_err_frac,
            "inactive_pred_side_rms": th_pred_rms,
        }

    g80 = 10.0 ** (-80.0 / 20.0)
    g55 = 10.0 ** (-55.0 / 20.0)
    shell_fractions = {
        "below_-80_dbfs": float(np.mean(frame_rms < g80)),
        "between_-80_and_-55_dbfs": float(np.mean((frame_rms >= g80) & (frame_rms < g55))),
        "between_-55_and_-45_dbfs": float(np.mean((frame_rms >= g55) & (frame_rms < gate_45))),
        "active_at_or_above_-45_dbfs": float(np.mean(frame_rms >= gate_45)),
    }

    return {
        "total_samples": int(n_samples),
        "framed_samples": int(framed_samples),
        "total_1s_frames": int(n_frames),
        "active_1s_frames": active_count,
        "inactive_1s_frames": inactive_count,
        "full_v_side_sdr_db": full_v_side_sdr_db,
        "active_only_v_side_sdr_db": active_only_v_side_sdr_db,
        "inactive_side_error_fraction": inactive_side_error_fraction,
        "active_side_error_fraction": active_side_error_fraction,
        "inactive_pred_side_rms": inactive_pred_side_rms,
        "active_sample_fraction": float(active_count / n_frames),
        "framed_side_error_energy": framed_side_error_energy,
        "active_side_error_energy": active_side_error_energy,
        "inactive_side_error_energy": inactive_side_error_energy,
        "inactive_frame_fractions": inactive_frame_fractions,
        "inactive_by_threshold": inactive_by_threshold,
        "dbfs_shell_fractions": shell_fractions,
    }


def _slice_band_stats(
    z_x: torch.Tensor,
    z_v: torch.Tensor,
    z_err: torch.Tensor,
    m_v: torch.Tensor,
    m_err: torch.Tensor,
    s_v_sq: torch.Tensor,
    s_err: torch.Tensor,
    phase_term: torch.Tensor,
    b0: int,
    b1: int,
    eps: float = 1e-12,
) -> dict:
    zx_b = z_x[:, :, b0:b1]
    zv_b = z_v[:, :, b0:b1]
    ze_b = z_err[:, :, b0:b1]

    err_e = float(ze_b.abs().square().sum().item())
    ref_e = float(zv_b.abs().square().sum().item())
    mix_e = float(zx_b.abs().square().sum().item())

    mv_b = m_v[:, b0:b1]
    me_b = m_err[:, b0:b1]
    sv_sq_b = s_v_sq[:, b0:b1]
    se_b = s_err[:, b0:b1]

    mid_err_e = float(me_b.abs().square().sum().item())
    mid_ref_e = float(mv_b.abs().square().sum().item())
    side_err_e = float(se_b.abs().square().sum().item())
    side_ref_e = float(sv_sq_b.sum().item())

    n_tf = float(me_b.numel())
    ipd_num = float((sv_sq_b * phase_term[:, b0:b1]).sum().item())
    ipd_den = side_ref_e

    return {
        "bin_start": int(b0),
        "bin_end": int(b1),
        "freq_hz_start": float(b0 * RATE / N_FFT),
        "freq_hz_end": float((b1 - 1) * RATE / N_FFT),
        "rel_complex_mse": float(err_e / max(ref_e, eps)),
        "rel_mix_complex_mse": float(err_e / max(mix_e, eps)),
        "mid_error": float(math.sqrt(mid_err_e / max(n_tf, 1.0))),
        "side_error": float(math.sqrt(side_err_e / max(n_tf, 1.0))),
        "mid_rel_error": float(mid_err_e / max(mid_ref_e, eps)),
        "side_rel_error": float(side_err_e / max(side_ref_e, eps)),
        "side_error_share": float(side_err_e / max(mid_err_e + side_err_e, eps)),
        "ipd_error": float(ipd_num / max(ipd_den, eps)) if ipd_den > 0.0 else 0.0,
        "err_energy": err_e,
        "ref_energy": ref_e,
        "mix_energy": mix_e,
        "mid_error_energy": mid_err_e,
        "mid_ref_energy": mid_ref_e,
        "side_error_energy": side_err_e,
        "side_ref_energy": side_ref_e,
        "ipd_weighted_num": ipd_num,
        "ipd_weight_den": ipd_den,
        "tf_bins": int(n_tf),
    }


def band62_and_stereo_profile(
    mix: np.ndarray | torch.Tensor,
    vocals_ref: np.ndarray | torch.Tensor,
    vocals_pred: np.ndarray | torch.Tensor,
    device: torch.device | str | None = None,
) -> dict:
    """Compute 62-band and 6-group complex MSE, Mid/Side error, and Side-weighted IPD error."""
    if device is None:
        if isinstance(vocals_pred, torch.Tensor):
            dev = vocals_pred.device
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        t_x = _as_batch_stereo_tensor(mix, dev)
        t_v = _as_batch_stereo_tensor(vocals_ref, dev)
        t_p = _as_batch_stereo_tensor(vocals_pred, dev)
        if t_x.shape != t_v.shape or t_x.shape != t_p.shape:
            raise ValueError(f"Shape mismatch: mix={tuple(t_x.shape)}, ref={tuple(t_v.shape)}, pred={tuple(t_p.shape)}")

        z_x = _stft_fp32(t_x)
        z_v = _stft_fp32(t_v)
        z_p = _stft_fp32(t_p)
        z_err = z_p - z_v

        m_v = 0.5 * (z_v[:, 0] + z_v[:, 1])
        m_p = 0.5 * (z_p[:, 0] + z_p[:, 1])
        m_err = m_p - m_v

        s_v = 0.5 * (z_v[:, 0] - z_v[:, 1])
        s_p = 0.5 * (z_p[:, 0] - z_p[:, 1])
        s_err = s_p - s_v
        s_v_sq = s_v.abs().square()

        dphi_ref = torch.angle(z_v[:, 0] * z_v[:, 1].conj())
        dphi_pred = torch.angle(z_p[:, 0] * z_p[:, 1].conj())
        phase_term = 1.0 - torch.cos(dphi_pred - dphi_ref)

        bands_out = []
        cursor = 0
        for idx, width in enumerate(BANDS):
            stats = _slice_band_stats(z_x, z_v, z_err, m_v, m_err, s_v_sq, s_err, phase_term, cursor, cursor + width)
            bands_out.append({"band_index": idx, "width": int(width), **stats})
            cursor += width

        groups_out = []
        for grp in BAND_GROUPS:
            stats = _slice_band_stats(
                z_x, z_v, z_err, m_v, m_err, s_v_sq, s_err, phase_term, grp["bin_start"], grp["bin_end"]
            )
            groups_out.append({
                "group_index": grp["index"],
                "name": grp["name"],
                "band_start": grp["band_start"],
                "band_end": grp["band_end"],
                **stats,
            })

        overall = _slice_band_stats(z_x, z_v, z_err, m_v, m_err, s_v_sq, s_err, phase_term, 0, z_v.shape[2])

    return {
        "bands": bands_out,
        "groups": groups_out,
        "overall": overall,
    }


def cirm_saturation_audit(
    mix_crop: np.ndarray | torch.Tensor,
    vocal_crop: np.ndarray | torch.Tensor,
    pred_mask: torch.Tensor,
) -> dict:
    """Measure ideal vs predicted complex ratio mask magnitude distributions and cap-2 vs cap-4 oracle SDR loss."""
    dev = pred_mask.device if isinstance(pred_mask, torch.Tensor) else torch.device("cpu")
    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        t_x = _as_batch_stereo_tensor(mix_crop, dev)
        t_v = _as_batch_stereo_tensor(vocal_crop, dev)
        m_pred = pred_mask.detach()
        if m_pred.ndim == 3:
            m_pred = m_pred.unsqueeze(0)
        if m_pred.shape[:3] != (t_x.shape[0], 2, N_FFT // 2 + 1):
            raise ValueError(f"Unexpected pred_mask shape {tuple(m_pred.shape)} for crop {tuple(t_x.shape)}")

        z_x = _stft_fp32(t_x)
        z_v = _stft_fp32(t_v)
        if m_pred.shape != z_x.shape:
            raise ValueError(f"Mask shape {tuple(m_pred.shape)} does not match STFT {tuple(z_x.shape)}")

        x_pow = z_x.abs().square()
        v_pow = z_v.abs().square()
        m_ideal = (z_v * z_x.conj()) / (x_pow + 1e-12)

        active = (v_pow > torch.clamp_min(1e-4 * v_pow.mean(dim=(-2, -1), keepdim=True), 1e-8)) & (x_pow > 1e-8)
        active_count = int(active.sum().item())
        total_bins = int(active.numel())

        q_probs = torch.tensor([0.50, 0.90, 0.95, 0.99], device=dev, dtype=torch.float32)
        q_names = ("p50", "p90", "p95", "p99")
        thresholds = (1.0, 1.5, 2.0, 4.0)

        if active_count > 0:
            mag_ideal = m_ideal.abs()[active].float()
            mag_pred = m_pred.abs()[active].float()
            ideal_q = dict(zip(q_names, torch.quantile(mag_ideal, q_probs).tolist()))
            pred_q = dict(zip(q_names, torch.quantile(mag_pred, q_probs).tolist()))
            ideal_gt = {f"gt_{th:.1f}": float((mag_ideal > th).float().mean().item()) for th in thresholds}
            pred_gt = {f"gt_{th:.1f}": float((mag_pred > th).float().mean().item()) for th in thresholds}
        else:
            ideal_q = {name: 0.0 for name in q_names}
            pred_q = {name: 0.0 for name in q_names}
            ideal_gt = {f"gt_{th:.1f}": 0.0 for th in thresholds}
            pred_gt = {f"gt_{th:.1f}": 0.0 for th in thresholds}

        length = t_x.shape[-1]
        v_uncapped = _istft_fp32(m_ideal * z_x, length).cpu().numpy()
        ideal_abs = m_ideal.abs().clamp_min(1e-12)
        m_cap2 = m_ideal * torch.clamp(2.0 / ideal_abs, max=1.0)
        m_cap4 = m_ideal * torch.clamp(4.0 / ideal_abs, max=1.0)
        v_cap2 = _istft_fp32(m_cap2 * z_x, length).cpu().numpy()
        v_cap4 = _istft_fp32(m_cap4 * z_x, length).cpu().numpy()
        v_ref_np = t_v.cpu().numpy()

        sdr_uncapped = compute_sdr(v_ref_np, v_uncapped)
        sdr_cap2 = compute_sdr(v_ref_np, v_cap2)
        sdr_cap4 = compute_sdr(v_ref_np, v_cap4)

        def _diff(a: float, b: float) -> float | None:
            if math.isfinite(a) and math.isfinite(b):
                return float(a - b)
            return None

    return {
        "active_tf_bins": active_count,
        "total_tf_bins": total_bins,
        "active_tf_fraction": float(active_count / max(total_bins, 1)),
        "ideal_mag_quantiles": ideal_q,
        "pred_mag_quantiles": pred_q,
        "ideal_exceed_fractions": ideal_gt,
        "pred_exceed_fractions": pred_gt,
        "oracle_uncapped_sdr_db": None if not math.isfinite(sdr_uncapped) else float(sdr_uncapped),
        "oracle_cap2_sdr_db": None if not math.isfinite(sdr_cap2) else float(sdr_cap2),
        "oracle_cap4_sdr_db": None if not math.isfinite(sdr_cap4) else float(sdr_cap4),
        "oracle_loss_cap2_vs_uncapped_db": _diff(sdr_uncapped, sdr_cap2),
        "oracle_loss_cap4_vs_uncapped_db": _diff(sdr_uncapped, sdr_cap4),
        "oracle_cap2_vs_cap4_sdr_loss_db": _diff(sdr_cap4, sdr_cap2),
    }


def boundary_and_scale_audit(
    model: torch.nn.Module,
    mix_crop: np.ndarray | torch.Tensor,
    vocal_crop: np.ndarray | torch.Tensor,
    scale_factors: tuple[float, ...] | list[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    edge_samples: int = 1024,
) -> dict:
    """Measure edge (first/last 1024 samples) vs interior RMSE and scale-equivariance drift."""
    param = next(model.parameters())
    dev = param.device
    was_training = model.training
    t_x = _as_batch_stereo_tensor(mix_crop, dev)
    t_v = _as_batch_stereo_tensor(vocal_crop, dev)
    if t_x.shape != t_v.shape:
        raise ValueError(f"Crop shape mismatch: mix={tuple(t_x.shape)} vs vocal={tuple(t_v.shape)}")
    if t_x.shape[-1] <= 2 * edge_samples:
        raise ValueError(f"Crop length {t_x.shape[-1]} must exceed 2 * {edge_samples}")

    v_np = t_v.cpu().numpy()
    try:
        model.eval()
        with torch.no_grad(), sdpa_kernel(BACKENDS), torch.autocast(dev.type, enabled=False):
            v_hat_unit, _ = model(t_x)
            err = (v_hat_unit.float() - t_v.float()).double()
            edge_err = torch.cat([err[..., :edge_samples], err[..., -edge_samples:]], dim=-1)
            interior_err = err[..., edge_samples:-edge_samples]
            edge_rmse = float(torch.sqrt(edge_err.square().mean()).item())
            interior_rmse = float(torch.sqrt(interior_err.square().mean()).item())
            unit_rms = float(torch.sqrt(v_hat_unit.double().square().mean()).item())
            unit_sdr = compute_sdr(v_np, v_hat_unit.cpu().numpy())

            scale_rows = []
            for factor in scale_factors:
                a = float(factor)
                if a <= 0.0:
                    raise ValueError(f"Scale factor must be positive, got {a}")
                v_hat_scaled, _ = model(t_x * a)
                v_rescaled = v_hat_scaled.float() / a
                drift_rmse = float(torch.sqrt((v_rescaled - v_hat_unit.float()).double().square().mean()).item())
                rel_drift = float(drift_rmse / max(unit_rms, 1e-12))
                scaled_sdr = compute_sdr(v_np, v_rescaled.cpu().numpy())
                sdr_drift = (
                    float(scaled_sdr - unit_sdr)
                    if (math.isfinite(scaled_sdr) and math.isfinite(unit_sdr))
                    else None
                )
                scale_rows.append({
                    "scale_factor": a,
                    "equivariance_rmse": drift_rmse,
                    "equivariance_rel_rms": rel_drift,
                    "vocal_sdr_db": None if not math.isfinite(scaled_sdr) else float(scaled_sdr),
                    "sdr_drift_from_unit_db": sdr_drift,
                })
    finally:
        model.train(was_training)

    return {
        "edge_samples_per_side": int(edge_samples),
        "edge_rmse": edge_rmse,
        "interior_rmse": interior_rmse,
        "edge_to_interior_rmse_ratio": float(edge_rmse / max(interior_rmse, 1e-12)),
        "unit_vocal_sdr_db": None if not math.isfinite(unit_sdr) else float(unit_sdr),
        "scale_equivariance": scale_rows,
    }


def exact_artist_permutation_test(
    deltas_by_artist: dict[str, float] | list[float] | tuple[float, ...],
    higher_is_better: bool = True,
) -> dict:
    """Exact paired sign-flip permutation test across G artist groups (2^G = 128 for G = 7)."""
    if isinstance(deltas_by_artist, dict):
        items = [(str(k), float(v)) for k, v in sorted(deltas_by_artist.items())]
    else:
        items = [(f"artist_{i}", float(v)) for i, v in enumerate(deltas_by_artist)]
    if not items:
        raise ValueError("Empty artist delta sequence")

    values = np.asarray([v for _, v in items], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite artist delta")
    g = len(values)
    obs_mean = float(np.mean(values))
    obs_median = float(np.median(values))

    walsh = [0.5 * (values[i] + values[j]) for i in range(g) for j in range(i, g)]
    hodges_lehmann = float(np.median(np.asarray(walsh, dtype=np.float64)))

    abs_obs = abs(obs_mean)
    extreme = 0
    total_assignments = 1 << g
    for signs in itertools.product((-1.0, 1.0), repeat=g):
        perm_mean = float(np.mean(np.asarray(signs, dtype=np.float64) * values))
        if abs(perm_mean) >= abs_obs - 1e-15:
            extreme += 1
    exact_p = float(extreme / total_assignments)

    if g > 1:
        loao_means = [float(np.mean(np.delete(values, idx))) for idx in range(g)]
        loao_min = float(min(loao_means))
        loao_max = float(max(loao_means))
    else:
        loao_min = obs_mean
        loao_max = obs_mean

    if higher_is_better:
        worst_artist_delta = float(np.min(values))
        artists_improved = int(np.sum(values > 0.0))
    else:
        worst_artist_delta = float(np.max(values))
        artists_improved = int(np.sum(values < 0.0))

    return {
        "n_artists": int(g),
        "n_sign_assignments": int(total_assignments),
        "higher_is_better": bool(higher_is_better),
        "mean_delta": obs_mean,
        "median_delta": obs_median,
        "hodges_lehmann_delta": hodges_lehmann,
        "exact_p_two_sided": exact_p,
        "loao_min": loao_min,
        "loao_max": loao_max,
        "worst_artist_delta": worst_artist_delta,
        "artists_improved": artists_improved,
        "artist_deltas": {k: v for k, v in items},
    }


def pj_deadzone_histogram(
    vocals_ref: np.ndarray | torch.Tensor,
    vocals_pred: np.ndarray | torch.Tensor,
    sample_rate: int = RATE,
    activity_dbfs: float = -45.0,
    eps: float = 1e-8,
) -> dict:
    """Compute 1-second signed projection P_j distribution on active frames, isolating (0.0, 0.05]."""
    ref = _as_stereo_fp64(vocals_ref, "vocals_ref")
    pred = _as_stereo_fp64(vocals_pred, "vocals_pred")
    if ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} != {pred.shape}")

    n_frames = ref.shape[1] // sample_rate
    if n_frames == 0:
        return {
            "active_frames": 0,
            "total_frames": 0,
            "counts": {label: 0 for label in PJ_BIN_LABELS},
            "frame_fractions": {label: 0.0 for label in PJ_BIN_LABELS},
            "energy_shares": {label: 0.0 for label in PJ_BIN_LABELS},
            "dead_zone_pos_0_to_0p05_count": 0,
            "dead_zone_pos_0_to_0p05_fraction": 0.0,
            "dead_zone_pos_0_to_0p05_energy_share": 0.0,
            "active_energies_sum": 0.0,
            "bin_energy_sums": {label: 0.0 for label in PJ_BIN_LABELS},
        }

    framed = n_frames * sample_rate
    v_sec = ref[:, :framed].reshape(2, n_frames, sample_rate)
    e_sec = (ref - pred)[:, :framed].reshape(2, n_frames, sample_rate)
    energies = np.sum(v_sec ** 2, axis=(0, 2))
    gate_energy = (10.0 ** (activity_dbfs / 20.0)) ** 2 * 2 * sample_rate
    active_idx = energies >= gate_energy

    active_count = int(np.sum(active_idx))
    counts = {label: 0 for label in PJ_BIN_LABELS}
    bin_energies = {label: 0.0 for label in PJ_BIN_LABELS}

    if active_count == 0:
        return {
            "active_frames": 0,
            "total_frames": int(n_frames),
            "counts": counts,
            "frame_fractions": {label: 0.0 for label in PJ_BIN_LABELS},
            "energy_shares": {label: 0.0 for label in PJ_BIN_LABELS},
            "dead_zone_pos_0_to_0p05_count": 0,
            "dead_zone_pos_0_to_0p05_fraction": 0.0,
            "dead_zone_pos_0_to_0p05_energy_share": 0.0,
            "active_energies_sum": 0.0,
            "bin_energy_sums": bin_energies,
        }

    v_act = v_sec[:, active_idx, :]
    e_act = e_sec[:, active_idx, :]
    act_energies = energies[active_idx]
    pj = np.sum(e_act * v_act, axis=(0, 2)) / np.maximum(act_energies, eps)
    total_act_energy = float(np.sum(act_energies))

    masks = {
        "(-inf, -0.20]": pj <= -0.20,
        "(-0.20, -0.05]": (pj > -0.20) & (pj <= -0.05),
        "(-0.05, 0.0]": (pj > -0.05) & (pj <= 0.0),
        "(0.0, 0.05]": (pj > 0.0) & (pj <= 0.05),
        "(0.05, 0.10]": (pj > 0.05) & (pj <= 0.10),
        "(0.10, 0.20]": (pj > 0.10) & (pj <= 0.20),
        "(0.20, 0.40]": (pj > 0.20) & (pj <= 0.40),
        "(0.40, +inf)": pj > 0.40,
    }
    for label in PJ_BIN_LABELS:
        m = masks[label]
        counts[label] = int(np.sum(m))
        bin_energies[label] = float(np.sum(act_energies[m]))

    frame_fractions = {label: float(counts[label] / active_count) for label in PJ_BIN_LABELS}
    energy_shares = {
        label: float(bin_energies[label] / total_act_energy) if total_act_energy > 0.0 else 0.0
        for label in PJ_BIN_LABELS
    }

    return {
        "active_frames": active_count,
        "total_frames": int(n_frames),
        "counts": counts,
        "frame_fractions": frame_fractions,
        "energy_shares": energy_shares,
        "dead_zone_pos_0_to_0p05_count": counts["(0.0, 0.05]"],
        "dead_zone_pos_0_to_0p05_fraction": frame_fractions["(0.0, 0.05]"],
        "dead_zone_pos_0_to_0p05_energy_share": energy_shares["(0.0, 0.05]"],
        "active_energies_sum": total_act_energy,
        "bin_energy_sums": bin_energies,
    }


def extended_song_diagnostics(
    mix: np.ndarray | torch.Tensor,
    vocals_ref: np.ndarray | torch.Tensor,
    inst_ref: np.ndarray | torch.Tensor,
    vocals_pred: np.ndarray | torch.Tensor,
    inst_pred: np.ndarray | torch.Tensor,
    sample_rate: int = RATE,
    thresholds_dbfs: tuple[float, ...] = (-45.0, -55.0, -80.0),
) -> dict:
    """Combine SI-SDR, leakage projections, active/inactive Side split, and P_j histogram."""
    v_ref = _as_stereo_fp64(vocals_ref, "vocals_ref")
    i_ref = _as_stereo_fp64(inst_ref, "inst_ref")
    v_pred = _as_stereo_fp64(vocals_pred, "vocals_pred")
    i_pred = _as_stereo_fp64(inst_pred, "inst_pred")
    _ = _as_stereo_fp64(mix, "mix")

    v_frame = compute_framewise_metrics(v_ref, v_pred, sample_rate=sample_rate, silence_threshold_db=-45.0)
    i_frame = compute_framewise_metrics(i_ref, i_pred, sample_rate=sample_rate, silence_threshold_db=-45.0)
    leak = compute_leakage_diagnostics(v_ref, i_ref, v_pred, i_pred)
    side_split = active_inactive_side_metrics(v_ref, v_pred, sample_rate=sample_rate, thresholds_dbfs=thresholds_dbfs)
    pj_hist = pj_deadzone_histogram(v_ref, v_pred, sample_rate=sample_rate, activity_dbfs=-45.0)

    return {
        "vocal_si_sdr_db": float(v_frame["median_si_sdr_db"]),
        "instrumental_si_sdr_db": float(i_frame["median_si_sdr_db"]),
        "signed_vocal_bleed_coeff": float(leak["vocal_to_inst_bleed_coeff"]),
        "inst_to_vocal_bleed_coeff": float(leak["inst_to_vocal_bleed_coeff"]),
        "active_inactive_side": side_split,
        "pj_histogram": pj_hist,
    }


def safe_artist_macro(rows: list[dict], metrics: tuple[str, ...] = METRICS) -> dict:
    """Compute artist-macro averages while skipping artist groups with no finite values for a metric."""
    by_artist: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_artist[row["artist_key"]].append(row)
    if not by_artist:
        raise ValueError("Empty panel")

    artist_macro_vals: dict[str, float | None] = {}
    valid_artist_counts: dict[str, int] = {}
    missing_metric_artists: dict[str, list[str]] = {}
    for key in metrics:
        means: list[float] = []
        missing: list[str] = []
        for artist in sorted(by_artist):
            values = [
                row[key]
                for row in by_artist[artist]
                if row.get(key) is not None and math.isfinite(row[key])
            ]
            if values:
                means.append(float(np.mean(values)))
            else:
                missing.append(artist)
        valid_artist_counts[key] = len(means)
        missing_metric_artists[key] = missing
        artist_macro_vals[key] = float(np.mean(means)) if means else None

    return {
        "artist_macro": artist_macro_vals,
        "valid_artist_counts": valid_artist_counts,
        "missing_metric_artists": missing_metric_artists,
    }
