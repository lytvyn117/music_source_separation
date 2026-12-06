"""Deterministic FP32 calibrated loss function for Exp17."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path
import torch

EXP17_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP17_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP17_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scratch_model import HOP, N_FFT, RATE

EXP17_WEIGHTS: dict[str, float] = {
    "complex_mse": 1.0,
    "logmag_l1": 0.5,
    "wave_l1": 2.0,
    "side_l1": 0.25,
    "asym_leak": 0.123,
    "reflect_mr_ms_logmag": 3.5,
}

EXP17_TERM_NAMES: tuple[str, ...] = (
    "complex_mse",
    "logmag_l1",
    "wave_l1",
    "side_l1",
    "asym_leak",
    "reflect_mr_ms_logmag",
)

MR_STFT_RESOLUTIONS: tuple[int, ...] = (512, 1024, 2048, 4096)


def _check_stereo_batch(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mixture.shape != estimate.shape or estimate.shape != target.shape:
        raise ValueError(
            f"Tensor shape mismatch: mixture={tuple(mixture.shape)}, "
            f"estimate={tuple(estimate.shape)}, target={tuple(target.shape)}"
        )
    if estimate.ndim != 3 or estimate.shape[1] != 2:
        raise ValueError(f"Expected [B, 2, L] stereo tensors, got {tuple(estimate.shape)}")
    return mixture.float(), estimate.float(), target.float()


def _reflect_pad_1d(wave: torch.Tensor, pad: int) -> torch.Tensor:
    """Deterministic 1D reflect padding compatible with torch.use_deterministic_algorithms(True) on CUDA."""
    if pad <= 0:
        return wave
    if wave.size(-1) <= pad:
        raise ValueError(f"Signal length {wave.size(-1)} must exceed reflection pad {pad}")
    return torch.cat(
        (wave[..., 1 : pad + 1].flip(-1), wave, wave[..., -pad - 1 : -1].flip(-1)),
        dim=-1,
    )


def _stft_reflect(
    wave: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    """Centered reflect-padded STFT implemented via deterministic slice-and-flip."""
    padded = _reflect_pad_1d(wave.flatten(0, 1), n_fft // 2)
    z = torch.stft(
        padded,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        center=False,
        return_complex=True,
    )
    return z.unflatten(0, (wave.size(0), wave.size(1)))


def asym_leak_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    activity_dbfs: float = -45.0,
    sample_rate: int = RATE,
) -> torch.Tensor:
    """Energy-weighted asymmetric projection penalty max(P, 0)^2 + 0.15 * max(-P - 0.05, 0)^2."""
    with torch.autocast(estimate.device.type, enabled=False):
        _, est, tgt = _check_stereo_batch(mixture, estimate, target)
        seconds = tgt.size(-1) // sample_rate
        if seconds < 1:
            raise ValueError("asym_leak_loss requires at least one complete 1-second frame")
        frames = seconds * sample_rate
        v = tgt[..., :frames].unflatten(-1, (seconds, sample_rate))
        error = (tgt - est)[..., :frames].unflatten(-1, (seconds, sample_rate))
        energy = v.square().sum(dim=(1, 3))
        gate = (10.0 ** (activity_dbfs / 20.0)) ** 2 * v.size(1) * sample_rate
        active = (energy >= gate).float()
        projection = (error * v).sum(dim=(1, 3)) / energy.clamp_min(1e-8)
        penalty = torch.relu(projection).square() + 0.15 * torch.relu(-projection - 0.05).square()
        weights = energy.detach() * active
        return (weights * penalty).sum() / weights.sum().clamp_min(1e-8)


def reflect_mr_ms_logmag_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    resolutions: tuple[int, ...] = MR_STFT_RESOLUTIONS,
) -> torch.Tensor:
    """Multi-resolution reflect-padded two-stem Mid/Side log1p(|Z| / scale) L1 loss."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_stereo_batch(mixture, estimate, target)
        per_res = []
        for n_fft in resolutions:
            win = torch.hann_window(n_fft, dtype=torch.float32, device=est.device)
            hop = n_fft // 4

            def _stft_ms(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                z = _stft_reflect(wave, n_fft=n_fft, hop_length=hop, window=win)
                mid = 0.5 * (z[:, 0] + z[:, 1])
                side = 0.5 * (z[:, 0] - z[:, 1])
                return mid, side

            x_m, x_s = _stft_ms(mix)
            v_m, v_s = _stft_ms(tgt)
            e_m, e_s = _stft_ms(est)

            scale_m_sq = x_m.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            scale_m = scale_m_sq.sqrt()
            side_ms = x_s.abs().square().mean(dim=(1, 2), keepdim=True)
            scale_s = (0.25 * scale_m_sq + 0.75 * side_ms).clamp_min(1e-8).sqrt()

            loss_vm = (torch.log1p(e_m.abs() / scale_m) - torch.log1p(v_m.abs() / scale_m)).abs().mean()
            loss_im = (
                torch.log1p((x_m - e_m).abs() / scale_m) - torch.log1p((x_m - v_m).abs() / scale_m)
            ).abs().mean()
            loss_vs = (torch.log1p(e_s.abs() / scale_s) - torch.log1p(v_s.abs() / scale_s)).abs().mean()
            loss_is = (
                torch.log1p((x_s - e_s).abs() / scale_s) - torch.log1p((x_s - v_s).abs() / scale_s)
            ).abs().mean()
            per_res.append(0.25 * (loss_vm + loss_im + loss_vs + loss_is))
        return torch.stack(per_res).mean()


def exp17_loss_terms(
    model: torch.nn.Module | None,
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    resolutions: tuple[int, ...] = MR_STFT_RESOLUTIONS,
    activity_dbfs: float = -45.0,
) -> dict[str, torch.Tensor]:
    """Compute all 6 unweighted Exp17 loss terms in explicit FP32 with reflect-padded STFTs."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_stereo_batch(mixture, estimate, target)
        window = (
            model.window.float()
            if (model is not None and hasattr(model, "window"))
            else torch.hann_window(N_FFT, dtype=torch.float32, device=est.device)
        )
        z_x = _stft_reflect(mix, N_FFT, HOP, window)
        z_v = _stft_reflect(tgt, N_FFT, HOP, window)
        z_est = _stft_reflect(est, N_FFT, HOP, window)

        scale = z_x.abs().square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8).sqrt()
        error = est - tgt
        wave_scale = mix.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()

        def _logmag(z: torch.Tensor) -> torch.Tensor:
            return torch.log1p(z.abs() / scale)

        def _log_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (_logmag(a) - _logmag(b)).abs().mean()

        return {
            "complex_mse": ((z_est - z_v).abs() / scale).square().mean(),
            "logmag_l1": 0.5 * (_log_l1(z_est, z_v) + _log_l1(z_x - z_est, z_x - z_v)),
            "wave_l1": (error / wave_scale).abs().mean(),
            "side_l1": ((error[:, 0] - error[:, 1]) / (2.0 * wave_scale[:, 0])).abs().mean(),
            "asym_leak": asym_leak_loss(mix, est, tgt, activity_dbfs=activity_dbfs),
            "reflect_mr_ms_logmag": reflect_mr_ms_logmag_loss(mix, est, tgt, resolutions=resolutions),
        }


def exp17_calibrated_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    *,
    model: torch.nn.Module | None = None,
    weights: dict[str, float] | None = None,
    resolutions: tuple[int, ...] = MR_STFT_RESOLUTIONS,
    activity_dbfs: float = -45.0,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Compute total calibrated Exp17 loss and unweighted/weighted per-term breakdown."""
    w = EXP17_WEIGHTS if weights is None else weights
    with torch.autocast(estimate.device.type, enabled=False):
        terms = exp17_loss_terms(
            model,
            mixture,
            estimate,
            target,
            resolutions=resolutions,
            activity_dbfs=activity_dbfs,
        )
        weighted = {k: float(w[k]) * terms[k] for k in EXP17_TERM_NAMES}
        total = sum(weighted.values())
        breakdown = {
            **terms,
            "weighted": weighted,
        }
        return total, breakdown
