"""Zero-parameter RMS-equivariant, cap-4.0 upgrade of Exp10 Separator for Exp20."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

EXP20_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP20_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scratch_model import BANDS, N_FFT, Separator

RMS_ANCHOR = 0.06424
RMS_FLOOR = 1e-5
MASK_CAP = 4.0
MASK_DENOM_SQ = 64.0


def radial_mask_cap(parts: torch.Tensor) -> torch.Tensor:
    """Apply slope-matched radial mask cap 4.0 (origin slope 4.0 / sqrt(64.0) == 0.5)."""
    return parts * (MASK_CAP * torch.rsqrt(MASK_DENOM_SQ + parts.square().sum(dim=-1, keepdim=True)))


class SeparatorExp20(Separator):
    """Exact Exp10 Separator wrapped with chunk-level FP32 RMS equivariance and cap-4.0 mask."""

    def __init__(self, checkpoint_blocks: bool = False, group_chunk: int = 0):
        super().__init__(checkpoint_blocks=checkpoint_blocks, group_chunk=group_chunk)

    def forward(self, x: torch.Tensor, return_mask: bool = False):
        if x.ndim != 3 or x.shape[1] != 2 or x.shape[-1] <= N_FFT // 2:
            raise ValueError("Expected [batch, 2, samples] with >1024 samples")

        with torch.autocast(x.device.type, enabled=False):
            x_f32 = x.float()
            rms = x_f32.square().mean(dim=(1, 2), keepdim=True).sqrt()
            inv_scale = rms.clamp_min(RMS_FLOOR) / RMS_ANCHOR
            x_norm = x_f32 / inv_scale

        z = self.spectrum(x_norm)
        values = torch.view_as_real(z.permute(0, 3, 2, 1)).flatten(-2)
        values = torch.asinh(values)
        tokens = torch.stack(
            [projection(band.flatten(-2)) for projection, band in zip(self.project, values.split(BANDS, dim=2))],
            dim=2,
        )
        for block in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False, preserve_rng_state=False)
            else:
                tokens = block(tokens)
        features = self.mask_features(tokens)
        raw = torch.cat(
            [head(features[:, :, k]).unflatten(-1, (band, 2, 2)) for k, (head, band) in enumerate(zip(self.readout, BANDS))],
            dim=2,
        )
        with torch.autocast(x.device.type, enabled=False):
            parts = raw.float()
            parts = radial_mask_cap(parts)
            mask = torch.view_as_complex(parts.contiguous()).permute(0, 3, 2, 1)
            v_norm = self.waveform(mask * z, x.shape[-1])
            vocals = v_norm * inv_scale
            instrumental = x_f32 - vocals
        return (vocals, instrumental, mask) if return_mask else (vocals, instrumental)
