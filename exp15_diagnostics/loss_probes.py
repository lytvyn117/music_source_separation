"""FP32 candidate Exp18 loss functions and autograd-safe gradient probes for Exp15."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel

EXP15_DIR = Path(__file__).resolve().parent
EXP10_DIR = EXP15_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
for _p in (str(EXP15_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from loss_candidates import WEIGHTS, normalized_mse_loss
from scratch_model import BANDS, RATE
from seal import BACKENDS

EXP10_LOSS_WEIGHTS = dict(WEIGHTS["normalized_mse_bleed"])
BASELINE_TERM_NAMES = ("complex_mse", "logmag_l1", "wave_l1", "side_l1", "leakage")
CANDIDATE_TERM_NAMES = ("asym_leak", "inact_l2_45", "inact_l2_55", "inact_l2_80", "reflect_mr_ms_logmag")
ALL_PROBE_TERM_NAMES = (*BASELINE_TERM_NAMES, "exp10_total", *CANDIDATE_TERM_NAMES)


def _check_wave_Pair(mixture: torch.Tensor, estimate: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mixture.shape != estimate.shape or estimate.shape != target.shape:
        raise ValueError(
            f"Tensor shape mismatch: mixture={tuple(mixture.shape)}, estimate={tuple(estimate.shape)}, target={tuple(target.shape)}"
        )
    if estimate.ndim != 3 or estimate.shape[1] != 2:
        raise ValueError(f"Expected [B, 2, L] stereo tensors, got {tuple(estimate.shape)}")
    return mixture.float(), estimate.float(), target.float()


def asym_leak_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    activity_dbfs: float = -45.0,
    sample_rate: int = RATE,
) -> torch.Tensor:
    """Energy-weighted asymmetric projection penalty max(P, 0)^2 + 0.15 * max(-P - 0.05, 0)^2."""
    with torch.autocast(estimate.device.type, enabled=False):
        _, est, tgt = _check_wave_Pair(mixture, estimate, target)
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


def inactive_vocal_l2_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    threshold_dbfs: float,
    sample_rate: int = RATE,
) -> torch.Tensor:
    """Mixture-power-normalized vocal prediction error energy on vocal-inactive seconds below threshold_dbfs."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_wave_Pair(mixture, estimate, target)
        seconds = tgt.size(-1) // sample_rate
        if seconds < 1:
            raise ValueError("inactive_vocal_l2_loss requires at least one complete 1-second frame")
        frames = seconds * sample_rate
        v = tgt[..., :frames].unflatten(-1, (seconds, sample_rate))
        est_sec = est[..., :frames].unflatten(-1, (seconds, sample_rate))
        v_ms = v.square().mean(dim=(1, 3))
        gate_ms = (10.0 ** (threshold_dbfs / 20.0)) ** 2
        inactive = (v_ms < gate_ms).float()
        mix_power = mix.square().mean(dim=(1, 2)).clamp_min(1e-8).unsqueeze(-1)
        frame_err_ms = (est_sec - v).square().mean(dim=(1, 3)) / mix_power
        return (frame_err_ms * inactive).sum() / inactive.sum().clamp_min(1.0)


def _reflect_pad_1d(wave: torch.Tensor, pad: int) -> torch.Tensor:
    """Deterministic 1D reflect padding compatible with torch.use_deterministic_algorithms(True) on CUDA."""
    if pad <= 0:
        return wave
    if wave.size(-1) <= pad:
        raise ValueError(f"Signal length {wave.size(-1)} must exceed reflection pad {pad}")
    return torch.cat((wave[..., 1 : pad + 1].flip(-1), wave, wave[..., -pad - 1 : -1].flip(-1)), dim=-1)


def reflect_mr_ms_logmag_loss(
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    resolutions: tuple[int, ...] = (512, 1024, 2048, 4096),
) -> torch.Tensor:
    """Multi-resolution reflect-padded two-stem Mid/Side log1p(|Z| / scale) L1 loss."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_wave_Pair(mixture, estimate, target)
        per_res = []
        for n_fft in resolutions:
            win = torch.hann_window(n_fft, dtype=torch.float32, device=est.device)
            hop = n_fft // 4
            pad = n_fft // 2

            def _stft_ms(wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                padded = _reflect_pad_1d(wave.flatten(0, 1), pad)
                z = torch.stft(
                    padded,
                    n_fft=n_fft,
                    hop_length=hop,
                    window=win,
                    center=False,
                    return_complex=True,
                ).unflatten(0, (wave.size(0), 2))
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


def compute_all_loss_terms(
    model: torch.nn.Module,
    mixture: torch.Tensor,
    estimate: torch.Tensor,
    target: torch.Tensor,
    resolutions: tuple[int, ...] = (512, 1024, 2048, 4096),
) -> dict[str, torch.Tensor]:
    """Compute all 5 Exp10 baseline terms, weighted Exp10 total, and Exp18 candidate terms in FP32."""
    with torch.autocast(estimate.device.type, enabled=False):
        mix, est, tgt = _check_wave_Pair(mixture, estimate, target)
        base = normalized_mse_loss(model, mix, est, tgt)
        exp10_total = sum(EXP10_LOSS_WEIGHTS[k] * base[k] for k in BASELINE_TERM_NAMES)
        return {
            **base,
            "exp10_total": exp10_total,
            "asym_leak": asym_leak_loss(mix, est, tgt),
            "inact_l2_45": inactive_vocal_l2_loss(mix, est, tgt, threshold_dbfs=-45.0),
            "inact_l2_55": inactive_vocal_l2_loss(mix, est, tgt, threshold_dbfs=-55.0),
            "inact_l2_80": inactive_vocal_l2_loss(mix, est, tgt, threshold_dbfs=-80.0),
            "reflect_mr_ms_logmag": reflect_mr_ms_logmag_loss(mix, est, tgt, resolutions=resolutions),
        }


def _pairwise_cosine_matrix(vectors: dict[str, torch.Tensor], names: tuple[str, ...]) -> tuple[dict, dict, dict]:
    norms: dict[str, float] = {}
    nonzero: dict[str, bool] = {}
    for k in names:
        n = float(vectors[k].norm().item())
        norms[k] = n
        nonzero[k] = n > 1e-30

    cos_matrix: dict[str, dict[str, float]] = {}
    for a in names:
        row: dict[str, float] = {}
        na = norms[a]
        va = vectors[a]
        for b in names:
            nb = norms[b]
            if na <= 1e-30 or nb <= 1e-30:
                row[b] = 0.0
            else:
                val = float(torch.dot(va, vectors[b]).item() / (na * nb))
                row[b] = max(-1.0, min(1.0, val))
        cos_matrix[a] = row
    return norms, nonzero, cos_matrix


def measure_batch_gradients(
    model: torch.nn.Module,
    x: torch.Tensor,
    v: torch.Tensor,
    resolutions: tuple[int, ...] = (512, 1024, 2048, 4096),
) -> dict:
    """Measure decoupled output-space and parameter-space gradients safely without optimizer state."""
    if x.shape != v.shape or x.ndim != 3 or x.shape[1] != 2:
        raise ValueError(f"Expected matching [B, 2, L] tensors, got x={tuple(x.shape)}, v={tuple(v.shape)}")

    named_params = list(model.named_parameters())
    params = [p for _, p in named_params]
    param_to_idx = {id(p): i for i, p in enumerate(params)}

    project_param_indices = [[param_to_idx[id(p)] for p in mod.parameters()] for mod in model.project]
    readout_param_indices = [[param_to_idx[id(p)] for p in mod.parameters()] for mod in model.readout]
    block_param_indices = [[param_to_idx[id(p)] for p in blk.parameters()] for blk in model.blocks]

    orig_training = model.training
    orig_ckpt = getattr(model, "checkpoint_blocks", False)
    orig_req_grad = [p.requires_grad for p in params]

    try:
        dev = x.device
        model.train()
        if hasattr(model, "checkpoint_blocks"):
            model.checkpoint_blocks = (dev.type == "cuda")
        for p in params:
            p.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        with sdpa_kernel(BACKENDS), torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
            y, _ = model(x)

        y_leaf = y.detach().float().requires_grad_(True)
        terms = compute_all_loss_terms(model, x.float(), y_leaf, v.float(), resolutions=resolutions)
        term_names = ALL_PROBE_TERM_NAMES

        loss_values = {k: float(terms[k].detach().item()) for k in term_names}
        g_y: dict[str, torch.Tensor] = {}
        for idx, k in enumerate(term_names):
            grad_out = torch.autograd.grad(
                terms[k],
                y_leaf,
                retain_graph=(idx + 1 < len(term_names)),
                allow_unused=False,
            )[0]
            if not bool(torch.isfinite(grad_out).all()):
                raise ValueError(f"Non-finite output-space gradient for term {k}")
            g_y[k] = grad_out.detach()

        out_vecs = {k: g_y[k].reshape(-1).cpu().double() for k in term_names}
        out_norms, out_nonzero, out_cos = _pairwise_cosine_matrix(out_vecs, term_names)

        # Compute parameter-space VJPs term by term using non-reentrant activation checkpointing on CUDA.
        param_vecs: dict[str, torch.Tensor] = {}
        project_band_norms: dict[str, list[float]] = {}
        readout_band_norms: dict[str, list[float]] = {}
        block_norms: dict[str, list[float]] = {}

        last_active_idx = max((i for i, name in enumerate(term_names) if out_nonzero[name]), default=-1)
        for idx, k in enumerate(term_names):
            if not out_nonzero[k]:
                grads_p = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            else:
                with sdpa_kernel(BACKENDS):
                    grads_raw = torch.autograd.grad(
                        y,
                        params,
                        grad_outputs=g_y[k].to(y.dtype),
                        retain_graph=(idx < last_active_idx),
                        allow_unused=True,
                    )
                grads_p = [
                    (torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float())
                    for p, g in zip(params, grads_raw)
                ]

            for g in grads_p:
                if not bool(torch.isfinite(g).all()):
                    raise ValueError(f"Non-finite parameter-space gradient for term {k}")

            param_vecs[k] = torch.cat([g.reshape(-1) for g in grads_p]).cpu().double()
            project_band_norms[k] = [
                float(torch.sqrt(sum(grads_p[pi].square().sum() for pi in idxs)).item())
                for idxs in project_param_indices
            ]
            readout_band_norms[k] = [
                float(torch.sqrt(sum(grads_p[pi].square().sum() for pi in idxs)).item())
                for idxs in readout_param_indices
            ]
            block_norms[k] = [
                float(torch.sqrt(sum(grads_p[pi].square().sum() for pi in idxs)).item())
                for idxs in block_param_indices
            ]
            del grads_p

        param_norms, param_nonzero, param_cos = _pairwise_cosine_matrix(param_vecs, term_names)

        # Free large graph and flat vectors before returning summary dict.
        del y, y_leaf, terms, g_y, out_vecs, param_vecs
    finally:
        model.zero_grad(set_to_none=True)
        if hasattr(model, "checkpoint_blocks"):
            model.checkpoint_blocks = orig_ckpt
        model.train(orig_training)
        for p, rg in zip(params, orig_req_grad):
            p.requires_grad_(rg)

    if not all(p.grad is None for p in model.parameters()):
        raise RuntimeError("Residual parameter gradients remain after measure_batch_gradients")

    return {
        "term_names": list(term_names),
        "loss_values": loss_values,
        "output_grad_l2": out_norms,
        "output_nonzero_grad": out_nonzero,
        "output_cosine_matrix": out_cos,
        "param_grad_l2": param_norms,
        "param_nonzero_grad": param_nonzero,
        "param_cosine_matrix": param_cos,
        "project_band_grad_l2": project_band_norms,
        "readout_band_grad_l2": readout_band_norms,
        "block_grad_l2": block_norms,
        "n_bands": len(BANDS),
        "n_blocks": len(model.blocks),
    }
