"""SeparatorV2B: RMS-equivariant stereo BS-RoFormer-inspired separator without input RMSNorm."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

EXP18B_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP18B_DIR.parent
EXP09_CORE_DIR = REPO_ROOT / "exp10_scratch" / "exp09_core"

if str(EXP09_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(EXP09_CORE_DIR))

from scratch_model import BANDS

RATE = 44100
N_FFT = 2048
HOP = 441
SEGMENT = 4 * RATE
WIDTH = 256
HEADS = 8
PAIRS = 6
RMS_ANCHOR = 0.06424
RMS_FLOOR = 1e-5
MASK_CAP = 4.0


def derive_bands_v2(
    bands: tuple[int, ...] = BANDS,
    split_min: int = 48,
    max_width: int = 33,
) -> tuple[int, ...]:
    """Subdivide coarse high-frequency bands into balanced sub-bands <= max_width."""
    out: list[int] = []
    for width in bands:
        if width < split_min:
            out.append(width)
        else:
            count = (width + max_width - 1) // max_width
            quot, rem = divmod(width, count)
            out.extend([quot] * (count - rem) + [quot + 1] * rem)
    result = tuple(out)
    assert sum(result) == sum(bands)
    assert max(result) <= max_width
    return result


BANDS_V2: tuple[int, ...] = derive_bands_v2()
assert sum(BANDS_V2) == N_FFT // 2 + 1 == 1025
assert max(BANDS_V2) <= 33


def head_hidden_dim(band_w: int) -> int:
    """Compute per-band GLU MLP hidden width."""
    return min(256, max(64, 4 * band_w))


_ROPE_CACHE: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def clear_rope_cache() -> None:
    """Clear cached RoPE cosine/sine tables."""
    _ROPE_CACHE.clear()


def rope_table(
    seq_len: int,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (cos, sin) RoPE tables keyed by (seq_len, device, dtype)."""
    if channels != WIDTH // HEADS:
        raise ValueError(f"Expected channels={WIDTH // HEADS}, got {channels}")
    key = (seq_len, device, dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        inverse = 10000.0 ** (
            -torch.arange(0, channels, 2, device=device, dtype=torch.float32) / channels
        )
        phase = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None] * inverse
        cached = (phase.cos().to(dtype), phase.sin().to(dtype))
        _ROPE_CACHE[key] = cached
    return cached


def rotate(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Apply rotary position embedding using a precomputed (cos, sin) table."""
    cosine, sine = table
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


def compute_bounded_mask(parts: torch.Tensor) -> torch.Tensor:
    """Smoothly cap complex ratio mask magnitude strictly below 4.0 with unit origin slope."""
    return MASK_CAP * parts * torch.rsqrt(MASK_CAP**2 + parts.square().sum(dim=-1, keepdim=True))


class AxisBlockV2(nn.Module):
    """Axial transformer block with cached RoPE on time axis only."""

    def __init__(self, axis: str, group_chunk: int = 0):
        super().__init__()
        if axis not in ("time", "band"):
            raise ValueError(f"Unknown axis: {axis!r}")
        self.axis = axis
        self.group_chunk = group_chunk
        self.pre_attn = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attn_out = nn.Linear(WIDTH, WIDTH)
        self.pre_ff = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def attend(self, seq: torch.Tensor) -> torch.Tensor:
        groups, length, _ = seq.shape
        q, k, v = self.qkv(seq).reshape(groups, length, 3, HEADS, WIDTH // HEADS).unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.axis == "time":
            table = rope_table(length, WIDTH // HEADS, q.device, q.dtype)
            q = rotate(q, table)
            k = rotate(k, table)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(groups, length, WIDTH)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        layout = tokens.transpose(1, 2) if self.axis == "time" else tokens
        shape = layout.shape
        seq = layout.reshape(-1, shape[-2], WIDTH)
        norm = self.pre_attn(seq)
        parts = norm.split(self.group_chunk) if self.group_chunk else (norm,)
        attn = torch.cat([self.attend(part) for part in parts], dim=0)
        seq = seq + self.attn_out(attn)
        seq = (seq + self.ff(self.pre_ff(seq))).reshape(shape)
        return seq.transpose(1, 2) if self.axis == "time" else seq


class SeparatorV2B(nn.Module):
    """RMS-equivariant stereo separator with direct asinh->Linear band projection."""

    def __init__(self, checkpoint_blocks: bool = False, group_chunk: int = 0):
        super().__init__()
        self.checkpoint_blocks = checkpoint_blocks
        self.project = nn.ModuleList(
            nn.Linear(8 * band_w, WIDTH)
            for band_w in BANDS_V2
        )
        self.band_pos_emb = nn.Parameter(torch.empty(1, 1, len(BANDS_V2), WIDTH))
        self.blocks = nn.ModuleList(
            AxisBlockV2(axis, group_chunk) for _ in range(PAIRS) for axis in ("time", "band")
        )
        self.readout = nn.ModuleList(
            nn.Sequential(
                nn.RMSNorm(WIDTH),
                nn.Linear(WIDTH, 2 * head_hidden_dim(band_w)),
                nn.GLU(dim=-1),
                nn.Linear(head_hidden_dim(band_w), 4 * band_w),
            )
            for band_w in BANDS_V2
        )
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.normal_(module.bias, std=0.002)
            elif isinstance(module, nn.LayerNorm):
                nn.init.normal_(module.weight, mean=1.0, std=0.005)
                nn.init.normal_(module.bias, std=0.002)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
        nn.init.normal_(self.band_pos_emb, mean=0.0, std=0.02)
        for head in self.readout:
            final_linear = head[-1]
            nn.init.normal_(final_linear.weight, mean=0.0, std=0.005)
            nn.init.zeros_(final_linear.bias)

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

    def project_bands(self, values: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [proj(band.flatten(-2)) for proj, band in zip(self.project, values.split(BANDS_V2, dim=2))],
            dim=2,
        )

    def forward(self, x: torch.Tensor, return_mask: bool = False):
        if x.ndim != 3 or x.shape[1] != 2 or x.shape[-1] <= N_FFT // 2:
            raise ValueError("Expected [batch, 2, samples] with >1024 samples")
        with torch.autocast(x.device.type, enabled=False):
            x_f32 = x.float()
            rms = x_f32.square().mean(dim=(1, 2), keepdim=True).sqrt()
            inv_scale = rms.clamp_min(RMS_FLOOR) / RMS_ANCHOR
            x_norm = x_f32 / inv_scale
            z = self.spectrum(x_norm)
            left, right = z[:, 0], z[:, 1]
            mid = 0.5 * (left + right)
            side = 0.5 * (left - right)
            # Stack (L, R, M, S) so real view yields [L_re, L_im, R_re, R_im, M_re, M_im, S_re, S_im].
            stereo_spec = torch.stack((left, right, mid, side), dim=-1).permute(0, 2, 1, 3)
            values = torch.asinh(torch.view_as_real(stereo_spec).flatten(-2))

        tokens = self.project_bands(values)
        tokens = tokens + self.band_pos_emb.to(tokens.dtype)
        for block in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False, preserve_rng_state=False)
            else:
                tokens = block(tokens)
        raw = torch.cat(
            [
                head(tokens[:, :, k]).unflatten(-1, (band_w, 2, 2))
                for k, (head, band_w) in enumerate(zip(self.readout, BANDS_V2))
            ],
            dim=2,
        )
        with torch.autocast(x.device.type, enabled=False):
            parts = raw.float()
            mask_parts = compute_bounded_mask(parts)
            mask = torch.view_as_complex(mask_parts.contiguous()).permute(0, 3, 2, 1)
            v_norm = self.waveform(mask * z, x.shape[-1])
            vocals = v_norm * inv_scale
            instrumental = x_f32 - vocals
        return (vocals, instrumental, mask) if return_mask else (vocals, instrumental)
