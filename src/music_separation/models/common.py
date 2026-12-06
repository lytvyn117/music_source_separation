"""Shared spectral constants, deterministic seeding, and rotary position embeddings."""

import os
import random

import numpy as np
import torch

RATE = 44100

N_FFT = 2048

HOP = 441

SEGMENT = 4 * RATE

BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)

def seed_all(seed, deterministic=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

def rope_table(length, channels, device):
    inverse = 10000.0 ** (-torch.arange(0, channels, 2, device=device, dtype=torch.float32) / channels)
    phase = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inverse
    return phase.cos(), phase.sin()

def rotate(x, table):
    cosine, sine = (part.to(x.dtype) for part in table)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine),
                       dim=-1).flatten(-2)
