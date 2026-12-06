"""Scaled 31.7M-parameter RMS-equivariant cap-4.0 BS-RoFormer separator for Exp22."""
import sys

sys.dont_write_bytecode = True

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

EXP22_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP22_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scratch_model import BANDS, HOP, N_FFT, RATE, SEGMENT, rope_table, rotate

BASE_WIDTH = 256
WIDTH = 384
HEADS = 8
HEAD_DIM = WIDTH // HEADS  # 48
PAIRS = 8
NUM_BLOCKS = 2 * PAIRS  # 16 alternating time/band AxisBlocks
EXPECTED_PARAMETERS = 31_716_740

RMS_ANCHOR = 0.06424
RMS_FLOOR = 1e-5
MASK_CAP = 4.0
MASK_DENOM_SQ = 64.0

WIDTH_INIT_SCALE = math.sqrt(BASE_WIDTH / WIDTH)
BASE_LINEAR_STD = 0.02
LINEAR_BIAS_STD = 0.002
LAYERNORM_WEIGHT_STD = 0.005
PROJECT_WEIGHT_STD = BASE_LINEAR_STD * WIDTH_INIT_SCALE
MASK_FEATURES_WEIGHT_STD = BASE_LINEAR_STD * WIDTH_INIT_SCALE
READOUT_WEIGHT_STD = 0.006 * WIDTH_INIT_SCALE
RESIDUAL_OUT_WEIGHT_STD = BASE_LINEAR_STD / math.sqrt(2.0 * NUM_BLOCKS)


def radial_mask_cap(parts: torch.Tensor) -> torch.Tensor:
    """Apply slope-matched radial mask cap 4.0 (origin slope 4.0 / sqrt(64.0) == 0.5)."""
    return parts * (MASK_CAP * torch.rsqrt(MASK_DENOM_SQ + parts.square().sum(dim=-1, keepdim=True)))


class AxisBlockExp22(nn.Module):
    """Axial transformer block (WIDTH=384, HEADS=8, head_dim=48) with RoPE attention."""

    def __init__(self, axis: str, group_chunk: int = 0):
        super().__init__()
        if axis not in ("time", "band"):
            raise ValueError(f"Unknown axis: {axis!r}")
        self.axis = axis
        self.group_chunk = int(group_chunk)
        self.pre_attn = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attn_out = nn.Linear(WIDTH, WIDTH)
        self.pre_ff = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )

    def attend(self, seq: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        groups, length, _ = seq.shape
        q, k, v = self.qkv(seq).reshape(groups, length, 3, HEADS, HEAD_DIM).unbind(2)
        q = rotate(q.transpose(1, 2), table)
        k = rotate(k.transpose(1, 2), table)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(groups, length, WIDTH)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        layout = tokens.transpose(1, 2) if self.axis == "time" else tokens
        shape = layout.shape
        seq = layout.reshape(-1, shape[-2], WIDTH)
        table = rope_table(seq.shape[1], HEAD_DIM, seq.device)
        norm = self.pre_attn(seq)
        parts = norm.split(self.group_chunk) if self.group_chunk else (norm,)
        attn = torch.cat([self.attend(part, table) for part in parts], dim=0)
        seq = seq + self.attn_out(attn)
        seq = (seq + self.ff(self.pre_ff(seq))).reshape(shape)
        return seq.transpose(1, 2) if self.axis == "time" else seq


class SeparatorExp22(nn.Module):
    """31.7M-param WIDTH=384, HEADS=8, PAIRS=8 separator with RMS equivariance and depth-scaled init."""

    def __init__(self, checkpoint_blocks: bool = False, group_chunk: int = 0):
        super().__init__()
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.project = nn.ModuleList(nn.Linear(4 * band, WIDTH) for band in BANDS)
        self.blocks = nn.ModuleList(
            AxisBlockExp22(axis, group_chunk) for _ in range(PAIRS) for axis in ("time", "band")
        )
        self.mask_features = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU())
        self.readout = nn.ModuleList(nn.Linear(WIDTH, 4 * band) for band in BANDS)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Depth- and width-scaled deterministic initialization for 16-block WIDTH=384 network."""
        residual_std = BASE_LINEAR_STD / math.sqrt(2.0 * len(self.blocks))
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                nn.init.normal_(module.weight, mean=1.0, std=LAYERNORM_WEIGHT_STD)
                nn.init.normal_(module.bias, std=LINEAR_BIAS_STD)
        for proj in self.project:
            nn.init.normal_(proj.weight, std=PROJECT_WEIGHT_STD)
            nn.init.normal_(proj.bias, std=LINEAR_BIAS_STD)
        for block in self.blocks:
            nn.init.normal_(block.qkv.weight, std=BASE_LINEAR_STD)
            nn.init.normal_(block.qkv.bias, std=LINEAR_BIAS_STD)
            nn.init.normal_(block.attn_out.weight, std=residual_std)
            nn.init.normal_(block.attn_out.bias, std=LINEAR_BIAS_STD)
            nn.init.normal_(block.ff[0].weight, std=BASE_LINEAR_STD)
            nn.init.normal_(block.ff[0].bias, std=LINEAR_BIAS_STD)
            nn.init.normal_(block.ff[2].weight, std=residual_std)
            nn.init.normal_(block.ff[2].bias, std=LINEAR_BIAS_STD)
        mf_linear = self.mask_features[1]
        nn.init.normal_(mf_linear.weight, std=MASK_FEATURES_WEIGHT_STD)
        nn.init.normal_(mf_linear.bias, std=LINEAR_BIAS_STD)
        for head in self.readout:
            nn.init.normal_(head.weight, std=READOUT_WEIGHT_STD)
            nn.init.normal_(head.bias, std=LINEAR_BIAS_STD)

    def spectrum(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 2 or x.shape[-1] <= N_FFT // 2:
            raise ValueError("Expected [batch, 2, samples] with >1024 samples")
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(
                x.float().flatten(0, 1),
                N_FFT,
                HOP,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )
        return spec.unflatten(0, (x.shape[0], 2))

    def waveform(self, z: torch.Tensor, length: int) -> torch.Tensor:
        with torch.autocast(z.device.type, enabled=False):
            wave = torch.istft(
                z.to(torch.complex64).flatten(0, 1),
                N_FFT,
                HOP,
                window=self.window.float(),
                center=True,
                length=length,
            )
        return wave.unflatten(0, (z.shape[0], 2))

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
            [
                head(features[:, :, k]).unflatten(-1, (band, 2, 2))
                for k, (head, band) in enumerate(zip(self.readout, BANDS))
            ],
            dim=2,
        )
        with torch.autocast(x.device.type, enabled=False):
            parts = radial_mask_cap(raw.float())
            mask = torch.view_as_complex(parts.contiguous()).permute(0, 3, 2, 1)
            v_norm = self.waveform(mask * z, x.shape[-1])
            vocals = v_norm * inv_scale
            instrumental = x_f32 - vocals
        return (vocals, instrumental, mask) if return_mask else (vocals, instrumental)
