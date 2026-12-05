"""Deterministic FP32 bleed-fix objective for Exp22."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import torch
from torch.nn import functional as F

EXP22_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP22_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scratch_model import HOP, N_FFT, RATE

INST_LOGMAG_KNEE_FACTOR = 0.10
ASYM_BLEED_HUBER_BETA = 0.10
VOCAL_ACTIVITY_RMS = 0.005
LEAKAGE_MARGIN = 0.05

EXP22_LOSS_WEIGHTS: dict[str, float] = {
    "complex_mse": 1.0,
    "logmag_l1": 0.5,
    "inst_logmag_l1": 0.35,
    "wave_l1": 2.0,
    "side_l1": 0.25,
    "leakage": 0.40,
    "asym_bleed": 0.30,
}

LOSS_TERM_NAMES_EXP22: tuple[str, ...] = (
    "complex_mse",
    "logmag_l1",
    "inst_logmag_l1",
    "wave_l1",
    "side_l1",
    "leakage",
    "asym_bleed",
)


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


def directional_projection_terms(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    sample_rate: int = RATE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-1s projection of (pred_i - target_i) onto target_v and vocal activity mask."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_stereo_batch(mixture, estimate, target)
        seconds = tgt.size(-1) // sample_rate
        if seconds < 1:
            raise ValueError("Vocal projection requires at least one complete one-second frame")
        frames = seconds * sample_rate
        pred_i = mix - est
        target_i = mix - tgt
        inst_err = (pred_i - target_i)[..., :frames].unflatten(-1, (seconds, sample_rate))
        v = tgt[..., :frames].unflatten(-1, (seconds, sample_rate))
        energy = v.square().sum(dim=(1, 3))
        active = energy > (VOCAL_ACTIVITY_RMS**2 * v.size(1) * sample_rate)
        proj_inst_on_vocal = (inst_err * v).sum(dim=(1, 3)) / energy.clamp_min(1e-8)
        return proj_inst_on_vocal, active


def exp22_loss(
    model: torch.nn.Module | None,
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """FP32 bleed-fix objective: normalized_mse_bleed + inst_logmag_l1 + asymmetric vocal-in-inst penalty."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_stereo_batch(mixture, estimate, target)
        window = (
            model.window.float()
            if (model is not None and hasattr(model, "window"))
            else torch.hann_window(N_FFT, dtype=torch.float32, device=est.device)
        )

        def spectrum(x: torch.Tensor) -> torch.Tensor:
            z = torch.stft(
                x.flatten(0, 1),
                N_FFT,
                HOP,
                window=window,
                return_complex=True,
                pad_mode="constant",
            )
            return z.unflatten(0, (x.size(0), x.size(1)))

        z_x = spectrum(mix)
        z_v = spectrum(tgt)
        z_est = spectrum(est)
        z_pred_i = z_x - z_est
        z_target_i = z_x - z_v

        scale = z_x.abs().square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8).sqrt()
        inst_knee = (INST_LOGMAG_KNEE_FACTOR * scale).clamp_min(1e-8)

        error = est - tgt
        wave_scale = mix.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()

        def vocal_logmag(z: torch.Tensor) -> torch.Tensor:
            return torch.log1p(z.abs() / scale)

        def inst_logmag(z: torch.Tensor) -> torch.Tensor:
            return torch.log1p(z.abs() / inst_knee)

        proj, active = directional_projection_terms(mix, est, tgt, sample_rate=RATE)
        active_f = active.float()
        active_denom = active_f.sum().clamp_min(1.0)

        sym_excess = (proj.abs() - LEAKAGE_MARGIN).relu().square()
        pos_proj = proj.relu()
        asym_pen = F.smooth_l1_loss(
            pos_proj,
            torch.zeros_like(pos_proj),
            reduction="none",
            beta=ASYM_BLEED_HUBER_BETA,
        )

        return {
            "complex_mse": ((z_est - z_v).abs() / scale).square().mean(),
            "logmag_l1": (vocal_logmag(z_est) - vocal_logmag(z_v)).abs().mean(),
            "inst_logmag_l1": (inst_logmag(z_pred_i) - inst_logmag(z_target_i)).abs().mean(),
            "wave_l1": (error / wave_scale).abs().mean(),
            "side_l1": ((error[:, 0] - error[:, 1]) / (2.0 * wave_scale[:, 0])).abs().mean(),
            "leakage": (sym_excess * active_f).sum() / active_denom,
            "asym_bleed": (asym_pen * active_f).sum() / active_denom,
        }


def get_loss_exp22(name: str = "exp22_bleed_fix"):
    if name == "exp22_bleed_fix":
        return exp22_loss
    raise ValueError(f"Unknown Exp22 objective: {name!r}")
