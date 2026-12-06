"""Isolated Exp18B SeparatorV2B training pilot, preflight, and GPU smoke verifier."""
import sys

sys.dont_write_bytecode = True

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

EXP18B_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP18B_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
EXP12_DIR = REPO_ROOT / "exp12_stereo_loss"

for _p in (str(EXP18B_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import (
    BEST_ALIASES,
    Store,
    atomic_file,
    capture_rng,
    file_hash,
    qualification_status,
    read_json,
    restore_rng,
    write_json,
)
from chunking import OverlapAdd, chunk_batch, chunk_starts
from data import RestrictedArchive, Shard, load_roster, open_references, verify_cache
from loss_candidates import WEIGHTS as LOSS_CANDIDATE_WEIGHTS, normalized_mse_loss
from metrics import compute_framewise_metrics
from model_v2b import BANDS_V2, SEGMENT, SeparatorV2B
from scratch_model import seed_all
from scratch_train import model_digest
from selection import decision
from shard_plan import sample_position
from validation import METRICS as EXP10_METRICS, energy, side_sdr

BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
CONFIG_PATH = EXP18B_DIR / "config_exp18b.json"
DEFAULT_RUN_DIR = EXP18B_DIR / "runs" / "exp18b_seed909"
EXP10_RUN_DIR = EXP10_DIR / "runs" / "exp10_seed909"
EXP12_HISTORY_PATH = EXP12_DIR / "runs" / "exp12_pilot_seed909" / "validation_history.json"
FAILURE_LOG = "first_compute_failure.json"
GIB = 1024**3
EPS = 1e-8

EXP10_LOSS_WEIGHTS = {k: float(v) for k, v in LOSS_CANDIDATE_WEIGHTS["normalized_mse_bleed"].items()}
LOSS_TERM_NAMES: tuple[str, ...] = (
    "complex_mse",
    "logmag_l1",
    "wave_l1",
    "side_l1",
    "leakage",
)

EXTENDED_METRICS = (
    *EXP10_METRICS,
    "vocal_si_sdr_db",
    "instrumental_si_sdr_db",
    "signed_vocal_bleed_coeff",
    "inst_to_vocal_bleed_coeff",
)

_FORBIDDEN_PATH_TOKENS = (
    "split_external_final",
    "split_internal",
    "data/raw/test",
    "musdb18/test",
    "external_final",
    "holdout",
    "runs/exp10_seed909/checkpoints",
)
_LOCKED_STEP_RE = re.compile(r"(?:^|/)step_\d{6}(?:/|$)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_safe_path(path_like: str | Path) -> str:
    raw = str(path_like)
    norm = raw.replace("\\", "/").casefold()
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in norm:
            raise ValueError(f"Forbidden or sealed/ACL-locked path rejected: {raw!r}")
    if _LOCKED_STEP_RE.search(norm) and "exp10_scratch" in norm:
        raise ValueError(f"ACL-locked Exp10 checkpoint path rejected: {raw!r}")
    return raw


def load_config(path: Path | None = None) -> dict:
    cfg = read_json(Path(path) if path is not None else CONFIG_PATH)
    if cfg.get("seed") != 909:
        raise ValueError(f"Expected seed=909, got {cfg.get('seed')}")
    if cfg.get("t_max") != 24000 or cfg["scheduler"]["T_max"] != 24000:
        raise ValueError("Expected T_max=24000")
    if cfg.get("loss_objective") != "normalized_mse_bleed":
        raise ValueError(f"Expected normalized_mse_bleed, got {cfg.get('loss_objective')!r}")
    if cfg.get("loss_weights") != EXP10_LOSS_WEIGHTS:
        raise ValueError("config_exp18b.json loss_weights mismatch with Exp10 normalized_mse_bleed")
    return cfg


def bind(cfg: dict | None = None) -> tuple[dict, dict]:
    config = load_config() if cfg is None else cfg
    roster = load_roster()
    exp10_cfg = read_json(EXP10_DIR / "config.json")
    if exp10_cfg["initial_model_sha256"] != config["expected_exp10_initial_model_sha256"]:
        raise ValueError("Exp10 initial_model_sha256 differs from config_exp18b.json")
    if exp10_cfg["exp09_settings"]["loss"] != config["loss_weights"]:
        raise ValueError("Exp10 loss weights differ from config_exp18b.json")
    if exp10_cfg["roster_sha256"] != config["expected_roster_sha256"]:
        raise ValueError("Exp10 roster_sha256 differs from config_exp18b.json")
    if config["validation"] != exp10_cfg["validation"]:
        raise ValueError("Validation settings differ from Exp10")
    if config["selection"] != exp10_cfg["selection"]:
        raise ValueError("Selection guardrails differ from Exp10")
    return config, roster


def resolve_archive(cfg: dict, roster: dict) -> Path:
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
            with RestrictedArchive(cand, roster["train"]) as arc:
                first_song = next(iter(roster["train"].values()))
                t0 = first_song["tracks"][0]
                info = arc.getinfo(t0["wav"])
                if info.file_size != t0["bytes"] or f"{info.CRC:08x}" != t0["crc32"]:
                    raise ValueError(f"Archive header mismatch for {t0['wav']} in {cand}")
            return cand
    raise FileNotFoundError(f"MoisesDB archive not found in candidates: {[str(c) for c in candidates]}")


def setup_deterministic_cuda(seed: int = 909) -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    seed_all(seed, deterministic=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This experiment requires native CUDA BF16")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "driver": sorted({line.strip() for line in driver if line.strip()}),
        "device_index": torch.cuda.current_device(),
        "numpy": np.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "threads": torch.get_num_threads(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "attention_backends": [backend.name for backend in BACKENDS],
    }


def memory_stats() -> dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "free_gib": free / GIB,
        "total_gib": total / GIB,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }


def provenance(config: dict, references: dict, runtime: dict, mode: str) -> dict:
    inputs = [
        CONFIG_PATH,
        EXP18B_DIR / "model_v2b.py",
        EXP18B_DIR / "train_exp18b.py",
        EXP10_DIR / "config.json",
        EXP10_DIR / "roster.json",
        EXP10_DIR / "checkpoint.py",
        EXP10_DIR / "selection.py",
        EXP10_DIR / "data.py",
        *sorted(EXP09_CORE_DIR.glob("*.py")),
    ]
    files_sha = {}
    for p in inputs:
        assert_safe_path(p)
        files_sha[p.relative_to(REPO_ROOT).as_posix()] = file_hash(p)
    payload = {
        "schema": 1,
        "experiment": config["experiment"],
        "mode": mode,
        "initialization": "random initialization from seed 909",
        "model": "SeparatorV2B",
        "bands_v2": list(BANDS_V2),
        "loss_objective": config["loss_objective"],
        "loss_weights": config["loss_weights"],
        "t_max": config["t_max"],
        "scheduler": config["scheduler"],
        "ema": config["ema"],
        "validation_weights": ["raw", "ema"],
        "stopping_weights": "ema",
        "initial_model_sha256": config["expected_initial_model_sha256"],
        "files_sha256": files_sha,
        "development_cache": references,
        "runtime": runtime,
    }
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"identity": identity, **payload}


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    return (
        param.ndim < 2
        or name == "band_pos_emb"
        or name.endswith(".band_pos_emb")
        or name.endswith(".bias")
        or "norm" in name.lower()
    )


def inspect_param_group_names(model: torch.nn.Module) -> dict[str, list[str]]:
    """Return parameter names partitioned into weight-decayed and zero-decay groups."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay_param(name, param):
            no_decay.append(name)
        else:
            decay.append(name)
    return {"decay": decay, "no_decay": no_decay}


def build_optimizer_param_groups(model: torch.nn.Module, weight_decay: float = 0.01) -> list[dict]:
    """Split parameters into 2D+ matrices (weight_decay) and norms/biases/band_pos_emb (0.0)."""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay_param(name, param):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def warmup_cosine_factor(
    step: int,
    warmup_steps: int = 500,
    total_steps: int = 24000,
    start_factor: float = 0.01,
    min_factor: float = 0.1,
) -> float:
    """Linear warmup over warmup_steps followed by cosine decay to min_factor at total_steps."""
    if step <= warmup_steps:
        return start_factor + (1.0 - start_factor) * (step / warmup_steps)
    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    lr: float = 3e-4,
    warmup_steps: int = 500,
    total_steps: int = 24000,
    start_factor: float = 0.01,
    eta_min: float = 3e-5,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a deterministic, weights_only-serializable warmup + cosine LambdaLR."""
    min_factor = float(eta_min) / float(lr)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: warmup_cosine_factor(
            step,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            start_factor=start_factor,
            min_factor=min_factor,
        ),
    )


def ema_decay_at_step(
    step: int,
    max_decay: float = 0.999,
    num_offset: float = 1.0,
    den_offset: float = 10.0,
) -> float:
    """Warmup-corrected EMA decay at 1-indexed optimizer step t."""
    if step < 1:
        raise ValueError(f"EMA step must be >= 1, got {step}")
    return min(float(max_decay), (num_offset + step) / (den_offset + step))


class WarmupEMA:
    """Exponential moving average with warmup-corrected decay min(max_decay, (1+t)/(10+t))."""

    def __init__(
        self,
        model: torch.nn.Module,
        max_decay: float = 0.999,
        num_offset: float = 1.0,
        den_offset: float = 10.0,
    ):
        self.max_decay = float(max_decay)
        self.num_offset = float(num_offset)
        self.den_offset = float(den_offset)
        self.updates = 0
        self.last_decay = 0.0
        self.weights = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> float:
        step = self.updates + 1
        decay_t = ema_decay_at_step(step, self.max_decay, self.num_offset, self.den_offset)
        for name, param in model.named_parameters():
            self.weights[name].lerp_(param.detach(), 1.0 - decay_t)
        self.updates = step
        self.last_decay = decay_t
        return decay_t

    def state_dict(self) -> dict:
        return {
            "max_decay": self.max_decay,
            "num_offset": self.num_offset,
            "den_offset": self.den_offset,
            "updates": self.updates,
            "last_decay": self.last_decay,
            "weights": self.weights,
        }

    def load_state_dict(self, state: dict) -> None:
        if (
            self.max_decay != state["max_decay"]
            or self.num_offset != state["num_offset"]
            or self.den_offset != state["den_offset"]
            or self.weights.keys() != state["weights"].keys()
        ):
            raise ValueError("EMA state does not match the model or configured decay")
        for name, weight in self.weights.items():
            weight.copy_(state["weights"][name])
        self.updates = int(state["updates"])
        self.last_decay = float(state["last_decay"])


def ema_digest(ema: WarmupEMA) -> str:
    h = hashlib.sha256()
    for key in sorted(ema.weights):
        h.update(key.encode())
        h.update(ema.weights[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


class SeparatorV2BRun:
    """Single-step BF16/FP32 training runner matching Exp10 loss and gradient clipping."""

    def __init__(
        self,
        model: torch.nn.Module,
        weights: dict[str, float],
        seed: int,
        amp: bool,
        *,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        clip_grad_l2: float = 1.0,
        warmup_steps: int = 500,
        start_factor: float = 0.01,
        eta_min: float = 3e-5,
        total: int = 24000,
    ):
        self.model = model
        self.weights = dict(weights)
        self.seed = seed
        self.amp = amp
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.clip_grad_l2 = float(clip_grad_l2)
        self.total = int(total)
        param_groups = build_optimizer_param_groups(model, weight_decay=self.weight_decay)
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            weight_decay=self.weight_decay,
            foreach=False,
            fused=False,
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            lr=self.lr,
            warmup_steps=warmup_steps,
            total_steps=self.total,
            start_factor=start_factor,
            eta_min=eta_min,
        )
        self.index = 0
        self.device = next(model.parameters()).device

    def step(self, mixture: torch.Tensor, target: torch.Tensor, *, accumulation: int = 1) -> dict[str, float]:
        if accumulation < 1 or len(mixture) != len(target) or len(mixture) % accumulation:
            raise ValueError("Batch must divide evenly into accumulation microbatches")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        terms = {key: torch.zeros((), device=self.device) for key in self.weights}
        for x, y in zip(mixture.chunk(accumulation), target.chunk(accumulation)):
            with torch.autocast(self.device.type, enabled=self.amp, dtype=torch.bfloat16):
                vocals, _ = self.model(x)
            parts = normalized_mse_loss(self.model, x, vocals, y)
            loss = sum(self.weights[k] * v for k, v in parts.items()) / accumulation
            loss.backward()
            for key, value in parts.items():
                terms[key] += value.detach() / accumulation
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.clip_grad_l2,
                error_if_nonfinite=True,
            )
        )
        metrics = {k: float(v) for k, v in terms.items()}
        metrics["loss"] = sum(self.weights[k] * v for k, v in metrics.items())
        if not np.isfinite(metrics["loss"]):
            raise ValueError("Nonfinite objective")
        lr_applied = float(self.optimizer.param_groups[0]["lr"])
        self.optimizer.step()
        self.scheduler.step()
        self.index += 1
        return {
            **metrics,
            "gradient_l2": grad_norm,
            "lr_applied": lr_applied,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }


class BatchSource:
    """Keep the exact Exp10 shard rotation and step-by-step crop schedule."""

    def __init__(self, archive: Path, out: Path, roster: dict, seed: int, limit: int | None = None):
        self.archive = archive
        self.out = out
        self.seed = seed
        self.limit = limit
        self.roster = roster["train"]
        self.plan = roster["shard_plan"]
        self.frames = {k: (n, None) for k, n in self.plan["frames_by_uuid"].items()}
        self.previous = None
        self.staging = []
        self.stack = ExitStack()
        self.readers = {}

    def __enter__(self):
        self.archive = self.stack.enter_context(RestrictedArchive(self.archive, self.roster))
        self.active = self.stack.enter_context(ExitStack())
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def address(self, update: int) -> tuple[int, list[tuple[str, int]]]:
        plan = self.plan
        return sample_position(
            plan["shards"],
            self.frames,
            SEGMENT,
            self.seed,
            update,
            4,
            plan["updates_per_shard"],
        )

    def batch(self, update: int) -> tuple[int, list[tuple[str, int]], tuple[torch.Tensor, torch.Tensor]]:
        group, addresses = self.address(update)
        if group != self.previous:
            start = perf_counter()
            self.active.close()
            shard = self.active.enter_context(Shard(self.out, self.plan["budget_bytes"]))
            keys = self.plan["shards"][group]
            if self.limit is not None:
                keys = sorted({key for step in range(self.limit) for key, _ in self.address(step)[1]})
            for key in keys:
                staged = shard.stage(self.archive, self.roster[key])
                if staged["frames"] != self.frames[key][0]:
                    raise ValueError(f"Training reference length changed: {key}")
            self.readers = {k: self.active.enter_context(shard.reader(k)) for k in keys}
            self.previous = group
            self.staging.append(
                {
                    "group": group,
                    "seconds": perf_counter() - start,
                    "songs": len(keys),
                    "peak_bytes": shard.peak_reserved_bytes,
                }
            )
        mixtures, targets = [], []
        for key, offset in addresses:
            mix, vocal, _ = self.readers[key](offset, SEGMENT)
            mixtures.append(mix.T)
            targets.append(vocal.T)
        return group, addresses, tuple(torch.from_numpy(np.stack(rows)).cuda() for rows in (mixtures, targets))


def song_metrics_exp18b(
    mix: np.ndarray,
    vocals: np.ndarray,
    inst: np.ndarray,
    pred_v: np.ndarray,
    pred_i: np.ndarray,
) -> dict[str, float | int]:
    if any(a.shape != mix.shape or not np.isfinite(a).all() for a in (mix, vocals, inst, pred_v, pred_i)):
        raise ValueError("Invalid reference or prediction")
    residual = float(np.abs(pred_v + pred_i - mix).max())
    if residual > 2e-5 * max(1.0, float(np.abs(mix).max())):
        raise ValueError(f"Predictions fail mixture consistency: residual={residual:.3e}")
    v_stats = compute_framewise_metrics(vocals, pred_v, silence_threshold_db=-45.0)
    i_stats = compute_framewise_metrics(inst, pred_i, silence_threshold_db=-45.0)
    projection = 0.0
    inst_projection = 0.0
    for start in range(0, mix.shape[1], 262144):
        end = start + 262144
        err_i = pred_i[:, start:end].astype(np.float64) - inst[:, start:end]
        err_v = pred_v[:, start:end].astype(np.float64) - vocals[:, start:end]
        projection += float(np.einsum("ij,ij->", err_i, vocals[:, start:end], dtype=np.float64))
        inst_projection += float(np.einsum("ij,ij->", err_v, inst[:, start:end], dtype=np.float64))
    bleed = projection / (energy(vocals) + EPS)
    inst_bleed = inst_projection / (energy(inst) + EPS)
    return {
        "vocal_sdr_db": float(v_stats["median_sdr_db"]),
        "instrumental_sdr_db": float(i_stats["median_sdr_db"]),
        "v_side_sdr_db": side_sdr(vocals, pred_v),
        "i_side_sdr_db": side_sdr(inst, pred_i),
        "abs_vocal_bleed_coeff": abs(bleed),
        "signed_vocal_bleed_coeff": bleed,
        "vocal_si_sdr_db": float(v_stats["median_si_sdr_db"]),
        "instrumental_si_sdr_db": float(i_stats["median_si_sdr_db"]),
        "inst_to_vocal_bleed_coeff": inst_bleed,
        "vocal_active_frames": int(v_stats["active_frames"]),
        "instrumental_active_frames": int(i_stats["active_frames"]),
        "mixture_max_abs": residual,
    }


def artist_macro_exp18b(rows: list[dict], metrics: tuple[str, ...] = EXTENDED_METRICS) -> dict[str, float]:
    by_artist = defaultdict(list)
    for row in rows:
        by_artist[row["artist_key"]].append(row)
    if not by_artist:
        raise ValueError("Empty development panel")
    result: dict[str, float] = {}
    for key in metrics:
        means = []
        for artist in sorted(by_artist):
            values = [row[key] for row in by_artist[artist] if row[key] is not None and math.isfinite(row[key])]
            if len(values) != len(by_artist[artist]):
                raise ValueError(f"Missing metric {key} in artist group {artist}")
            means.append(float(np.mean(values)))
        result[key] = float(np.mean(means))
    return result


@torch.inference_mode()
def evaluate_exp18b(
    model: torch.nn.Module,
    development: dict,
    device: torch.device,
    ids=None,
    reference_loader=open_references,
) -> dict:
    if model.training:
        raise ValueError("Evaluation requires an evaluation-mode model")
    rows = []
    for key in (development if ids is None else ids):
        with reference_loader(development, key) as refs:
            vocals, instrumental = (np.ascontiguousarray(r.T) for r in refs)
        mix = vocals + instrumental
        starts = chunk_starts(mix.shape[1], SEGMENT, 0.5)
        accumulator = OverlapAdd(2, mix.shape[1], SEGMENT, len(starts) > 1)
        for start in starts:
            wave = torch.from_numpy(chunk_batch(mix, [start], SEGMENT))
            pred, _ = model(wave.to(device))
            accumulator.add(pred[0].cpu().numpy(), start)
        pred_v = accumulator.finish()
        rows.append(
            {
                "uuid": key,
                "artist_key": development[key]["artist_key"],
                "chunks": len(starts),
                **song_metrics_exp18b(mix, vocals, instrumental, pred_v, mix - pred_v),
            }
        )
    return {"songs": rows, "artist_macro": artist_macro_exp18b(rows)}


class Experiment18B:
    def __init__(self, config: dict, identity: str, device: torch.device):
        self.config = config
        self.identity = identity
        self.device = device
        seed_all(int(config["seed"]), deterministic=torch.are_deterministic_algorithms_enabled())
        model = SeparatorV2B(checkpoint_blocks=bool(config["activation_checkpointing"])).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params != int(config["expected_model_parameters"]):
            raise RuntimeError(f"Parameter count mismatch: {n_params} != {config['expected_model_parameters']}")
        digest = model_digest(model)
        if digest != config["expected_initial_model_sha256"]:
            raise RuntimeError(f"Initial model SHA-256 mismatch: {digest} != {config['expected_initial_model_sha256']}")
        self.initial_model_sha256 = digest
        self.weights = dict(config["loss_weights"])
        opt_cfg = config["optimizer"]
        sched_cfg = config["scheduler"]
        ema_cfg = config["ema"]
        self.raw = SeparatorV2BRun(
            model,
            self.weights,
            int(config["seed"]),
            device.type == "cuda",
            lr=opt_cfg["lr"],
            weight_decay=opt_cfg["weight_decay"],
            clip_grad_l2=opt_cfg["clip_grad_l2"],
            warmup_steps=sched_cfg["warmup_steps"],
            start_factor=sched_cfg["start_factor"],
            eta_min=sched_cfg["eta_min"],
            total=config["t_max"],
        )
        self.ema = WarmupEMA(
            model,
            max_decay=ema_cfg["max_decay"],
            num_offset=ema_cfg["warmup_num_offset"],
            den_offset=ema_cfg["warmup_den_offset"],
        )
        self.history: list[dict] = []

    @property
    def step(self) -> int:
        return self.raw.index

    def update(self, batch: tuple[torch.Tensor, torch.Tensor]) -> dict[str, float]:
        metrics = self.raw.step(*batch, accumulation=int(self.config.get("accumulation", 1)))
        ema_decay = self.ema.update(self.raw.model)
        for term in LOSS_TERM_NAMES:
            metrics[f"weighted_{term}"] = float(self.weights[term]) * float(metrics[term])
        metrics["ema_decay"] = float(ema_decay)
        return metrics

    def validate(self, development: dict, ids=None, reference_loader=open_references) -> dict:
        rng = capture_rng(self.device)
        ids = None if ids is None else tuple(ids)
        summary = {}
        try:
            eval_model = deepcopy(self.raw.model).eval().requires_grad_(False)
            with sdpa_kernel(BACKENDS), torch.autocast(self.device.type, enabled=False):
                for weights_name in ("raw", "ema"):
                    restore_rng(rng, self.device)
                    if weights_name == "ema":
                        eval_model.load_state_dict(self.ema.weights, strict=True)
                    started = perf_counter()
                    summary[weights_name] = {
                        **evaluate_exp18b(eval_model, development, self.device, ids, reference_loader=reference_loader),
                        "seconds": perf_counter() - started,
                    }
            return summary
        finally:
            restore_rng(rng, self.device)

    def record(self, summary: dict) -> None:
        scores = {name: arm["artist_macro"] for name, arm in summary.items()}
        new = decision(self.history, self.step, scores, self.config["selection"])
        self.history.append({"step": self.step, "validation": summary, "selection": new})

    def state(self) -> dict:
        return {
            "identity": self.identity,
            "step": self.step,
            "raw_model": self.raw.model.state_dict(),
            "optimizer": self.raw.optimizer.state_dict(),
            "scheduler": self.raw.scheduler.state_dict(),
            "ema": self.ema.state_dict(),
            "rng": capture_rng(self.device),
            "history": self.history,
        }

    def restore(self, state: dict) -> None:
        step = state["step"]
        if (
            state["identity"] != self.identity
            or step != state["ema"]["updates"]
            or step != state["scheduler"]["last_epoch"]
        ):
            raise ValueError("Checkpoint state does not match this experiment/update")
        self.raw.model.load_state_dict(state["raw_model"], strict=True)
        self.raw.optimizer.load_state_dict(state["optimizer"])
        self.raw.scheduler.load_state_dict(state["scheduler"])
        self.ema.load_state_dict(state["ema"])
        self.raw.index = step
        self.history = state["history"]
        restore_rng(state["rng"], self.device)


def replay_log(path: Path, step: int) -> None:
    if not path.exists():
        return
    retained = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["step"] > step:
            break
        retained.append(line)
    payload = "".join(line + "\n" for line in retained).encode()
    atomic_file(path, lambda handle: handle.write(payload))


def open_state(store: Store, record: dict, run: Experiment18B, resume: bool):
    run_file = store.root / "run.json"
    if resume:
        if run_file.is_file() and read_json(run_file) != record:
            raise ValueError("Run source, configuration, reference data or environment changed")
        if store.published():
            if not run_file.is_file():
                raise ValueError("Committed checkpoint has no run provenance")
            return store.recover()
        aliases = ("latest.pt", "steps.jsonl", *(f"{name}.pt" for name in BEST_ALIASES))
        if any((store.root / name).exists() for name in aliases):
            raise ValueError("Run outputs exist without a numbered checkpoint")
    write_json(run_file, record)
    store.commit(run.state())
    return None


@contextmanager
def track_compute_failure(out: Path, step: int, phase: str):
    try:
        yield
    except Exception as error:
        path = out / FAILURE_LOG
        if not path.exists():
            write_json(
                path,
                {
                    "step": step,
                    "phase": phase,
                    "error": type(error).__name__,
                    "detail": str(error),
                },
            )
        raise


def exact_artist_permutation_test(
    deltas_by_artist: dict[str, float],
    higher_is_better: bool = True,
) -> dict:
    items = [(str(k), float(v)) for k, v in sorted(deltas_by_artist.items())]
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


def _artist_means_for_arm(arm: dict, development: dict, metrics: tuple[str, ...]) -> tuple[dict, dict, dict]:
    songs = {row["uuid"]: row for row in arm["songs"]}
    if songs.keys() != development.keys():
        raise ValueError("Validation song UUIDs differ from frozen development panel")
    by_artist = defaultdict(list)
    for key, row in songs.items():
        if row["artist_key"] != development[key]["artist_key"]:
            raise ValueError(f"Artist mismatch for {key}")
        by_artist[row["artist_key"]].append(row)
    per_artist = {}
    for artist in sorted(by_artist):
        per_artist[artist] = {
            m: float(np.mean([r[m] for r in by_artist[artist]]))
            for m in metrics
        }
    macro = {m: float(np.mean([per_artist[a][m] for a in sorted(per_artist)])) for m in metrics}
    return songs, per_artist, macro


COMPARISON_METRICS: tuple[tuple[str, bool], ...] = (
    ("vocal_sdr_db", True),
    ("instrumental_sdr_db", True),
    ("v_side_sdr_db", True),
    ("i_side_sdr_db", True),
    ("abs_vocal_bleed_coeff", False),
    ("signed_vocal_bleed_coeff", False),
)


def compare_against_baseline(exp18b_val: dict, baseline_val: dict, development: dict, baseline_label: str) -> dict:
    shared_metrics = tuple(m for m, _ in COMPARISON_METRICS)
    arms_out = {}
    for arm_name in ("raw", "ema"):
        new_songs, new_artists, new_macro = _artist_means_for_arm(exp18b_val[arm_name], development, shared_metrics)
        old_songs, old_artists, old_macro = _artist_means_for_arm(baseline_val[arm_name], development, shared_metrics)
        stats = {}
        for metric_key, higher in COMPARISON_METRICS:
            deltas_by_artist = {
                a: new_artists[a][metric_key] - old_artists[a][metric_key]
                for a in sorted(new_artists)
            }
            stats[metric_key] = {
                "exp18b": new_macro[metric_key],
                baseline_label: old_macro[metric_key],
                "delta": new_macro[metric_key] - old_macro[metric_key],
                **exact_artist_permutation_test(deltas_by_artist, higher_is_better=higher),
            }
        joint_artists = [
            a
            for a in sorted(new_artists)
            if (new_artists[a]["v_side_sdr_db"] - old_artists[a]["v_side_sdr_db"]) > 0.0
            and (new_artists[a]["abs_vocal_bleed_coeff"] - old_artists[a]["abs_vocal_bleed_coeff"]) < 0.0
        ]
        worst_new_res = max(float(r["mixture_max_abs"]) for r in new_songs.values())
        worst_old_res = max(float(r["mixture_max_abs"]) for r in old_songs.values())
        arms_out[arm_name] = {
            "metrics": stats,
            "joint_v_side_and_bleed_artists": joint_artists,
            "joint_v_side_and_bleed_count": len(joint_artists),
            "exp18b_max_mixture_residual": worst_new_res,
            f"{baseline_label}_max_mixture_residual": worst_old_res,
        }
    return arms_out


def evaluate_pilot_gates(
    exp18b_val: dict,
    exp10_val: dict,
    development: dict,
    gates_cfg: dict,
    clean_compute_history: bool = True,
) -> dict:
    comp = compare_against_baseline(exp18b_val, exp10_val, development, "exp10")
    branch_results = {}
    for arm_name in ("raw", "ema"):
        m = comp[arm_name]["metrics"]
        v_sdr = m["vocal_sdr_db"]
        loao_positive = v_sdr["loao_min"] > 0.0 if gates_cfg.get("require_positive_vocal_sdr_loao_min", True) else True
        checks = {
            "vocal_sdr_db": v_sdr["delta"] >= gates_cfg["vocal_sdr_db_min_delta"],
            "instrumental_sdr_db": m["instrumental_sdr_db"]["delta"] >= gates_cfg["instrumental_sdr_db_min_delta"],
            "v_side_sdr_db": m["v_side_sdr_db"]["delta"] >= gates_cfg["v_side_sdr_db_min_delta"],
            "abs_vocal_bleed_coeff": m["abs_vocal_bleed_coeff"]["delta"] <= gates_cfg["abs_vocal_bleed_coeff_max_delta"],
            "vocal_sdr_artists_5_of_7": v_sdr["artists_improved"] >= gates_cfg["min_vocal_sdr_artists_improved"],
            "vocal_sdr_loao_min_positive": bool(loao_positive),
        }
        branch_results[arm_name] = {
            "passes_go_criteria": all(checks.values()),
            "checks": checks,
            "vocal_sdr_artists_improved": v_sdr["artists_improved"],
            "vocal_sdr_loao_min": v_sdr["loao_min"],
            "v_side_artists_improved": m["v_side_sdr_db"]["artists_improved"],
            "bleed_artists_improved": m["abs_vocal_bleed_coeff"]["artists_improved"],
            "joint_v_side_and_bleed_count": comp[arm_name]["joint_v_side_and_bleed_count"],
        }

    def _non_catastrophic(arm_name: str) -> bool:
        m = comp[arm_name]["metrics"]
        return (
            m["vocal_sdr_db"]["delta"] >= gates_cfg["other_branch_vocal_sdr_min_delta"]
            and m["abs_vocal_bleed_coeff"]["delta"] <= gates_cfg["other_branch_bleed_max_delta"]
        )

    raw_safe = _non_catastrophic("raw")
    ema_safe = _non_catastrophic("ema")
    raw_go = branch_results["raw"]["passes_go_criteria"] and ema_safe
    ema_go = branch_results["ema"]["passes_go_criteria"] and raw_safe

    nogo_vocal = all(
        comp[arm]["metrics"]["vocal_sdr_db"]["delta"] < gates_cfg["nogo_vocal_sdr_drop_lt"]
        for arm in ("raw", "ema")
    )
    nogo_bleed = all(
        comp[arm]["metrics"]["abs_vocal_bleed_coeff"]["delta"] > gates_cfg["nogo_bleed_worse_gt"]
        for arm in ("raw", "ema")
    )

    if not clean_compute_history:
        verdict = "NO_GO"
        reason = "Compute or validation failure logged during pilot."
    elif nogo_vocal or nogo_bleed:
        verdict = "NO_GO"
        reason = "Both Raw and EMA triggered preregistered NO-GO regression thresholds."
    elif raw_go or ema_go:
        verdict = "GO"
        qualifying = [arm for arm, ok in (("raw", raw_go), ("ema", ema_go)) if ok]
        reason = f"Qualifying branch(es) {qualifying} cleared all GO criteria and cross-branch guardrails."
    else:
        verdict = "INCONCLUSIVE"
        reason = "Neither branch cleared all GO criteria, and NO-GO thresholds were not triggered on both branches."

    return {
        "decision": verdict,
        "reason": reason,
        "clean_compute_history": bool(clean_compute_history),
        "raw_qualifies_go": bool(raw_go),
        "ema_qualifies_go": bool(ema_go),
        "cross_branch_non_catastrophic": {"raw_safe": bool(raw_safe), "ema_safe": bool(ema_safe)},
        "nogo_triggers": {
            "vocal_sdr_drop_lt_n0p05db_both": bool(nogo_vocal),
            "bleed_worse_gt_1pp_both": bool(nogo_bleed),
        },
        "branches": branch_results,
        "comparison_vs_exp10": comp,
    }


def _render_pilot_markdown(report: dict) -> str:
    gate = report["gate_evaluation"]
    lines = [
        "# EXP18B SeparatorV2B Step-6,000 Pilot Report",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        f"Decision: **{gate['decision']}**",
        f"Reason: {gate['reason']}",
        "",
        "## Step-6,000 vs Exp10 (7-Artist Macro, 128-Permutation Exact p-value)",
        "",
    ]
    for arm in ("raw", "ema"):
        comp = gate["comparison_vs_exp10"][arm]
        m = comp["metrics"]
        lines += [
            f"### {arm.upper()} (Vocal SDR Improved: {m['vocal_sdr_db']['artists_improved']}/7 artists, "
            f"Joint V-Side + Bleed Improved: {comp['joint_v_side_and_bleed_count']}/7 artists)",
            "",
            "| Metric | Exp18B | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, _ in COMPARISON_METRICS:
            row = m[key]
            loao = f"[{row['loao_min']:+.4f}, {row['loao_max']:+.4f}]"
            lines.append(
                f"| {key} | {row['exp18b']:.4f} | {row['exp10']:.4f} | {row['delta']:+.4f} | "
                f"{row['hodges_lehmann_delta']:+.4f} | {row['exact_p_two_sided']:.6f} | {loao} | "
                f"{row['artists_improved']}/7 |"
            )
        lines.append("")
    lines += [
        "## Extended Step-6,000 Metrics (Exp18B Only)",
        "",
        "| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ("raw", "ema"):
        macro = report["exp18b_step_6000"][arm]["artist_macro"]
        lines.append(
            f"| {arm.upper()} | {macro['vocal_si_sdr_db']:.4f} | {macro['instrumental_si_sdr_db']:.4f} | "
            f"{macro['signed_vocal_bleed_coeff']:+.5f} | {macro['inst_to_vocal_bleed_coeff']:+.5f} |"
        )
    lines.append("")
    if report.get("comparison_vs_exp12") is not None:
        lines += ["## Step-6,000 vs Exp12", ""]
        for arm in ("raw", "ema"):
            m12 = report["comparison_vs_exp12"][arm]["metrics"]
            lines.append(
                f"- **{arm.upper()}**: Vocal SDR {m12['vocal_sdr_db']['delta']:+.4f} dB, "
                f"V-Side SDR {m12['v_side_sdr_db']['delta']:+.4f} dB, "
                f"Abs Bleed {m12['abs_vocal_bleed_coeff']['delta'] * 100:+.4f} pp"
            )
        lines.append("")
    return "\n".join(lines)


def generate_pilot_report(run_dir: Path, config: dict, development: dict) -> dict:
    history = read_json(run_dir / "validation_history.json")
    step6k = next((r for r in history if r["step"] == config["pilot_steps"]), None)
    if step6k is None:
        raise ValueError(f"Step {config['pilot_steps']} validation entry not found in {run_dir}")
    exp10_hist_path = EXP10_RUN_DIR / "validation_history.json"
    if file_hash(exp10_hist_path) != config["expected_exp10_validation_history_sha256"]:
        raise ValueError("Exp10 validation_history.json SHA-256 mismatch")
    exp10_6k = next(r["validation"] for r in read_json(exp10_hist_path) if r["step"] == config["pilot_steps"])

    failure_path = run_dir / FAILURE_LOG
    clean_compute = not failure_path.exists()
    gate_eval = evaluate_pilot_gates(
        step6k["validation"],
        exp10_6k,
        development,
        config["pilot_gates_step_6000"],
        clean_compute_history=clean_compute,
    )
    comp_exp12 = None
    if EXP12_HISTORY_PATH.is_file() and file_hash(EXP12_HISTORY_PATH) == config["expected_exp12_validation_history_sha256"]:
        exp12_6k = next((r["validation"] for r in read_json(EXP12_HISTORY_PATH) if r["step"] == config["pilot_steps"]), None)
        if exp12_6k is not None:
            comp_exp12 = compare_against_baseline(step6k["validation"], exp12_6k, development, "exp12")

    report = {
        "generated_utc": utc_now(),
        "step": config["pilot_steps"],
        "t_max": config["t_max"],
        "loss_objective": config["loss_objective"],
        "loss_weights": config["loss_weights"],
        "exp18b_step_6000": step6k["validation"],
        "gate_evaluation": gate_eval,
        "comparison_vs_exp12": comp_exp12,
    }
    write_json(run_dir / "EXP18B_PILOT_RESULTS.json", report)
    (run_dir / "EXP18B_PILOT_REPORT.md").write_text(_render_pilot_markdown(report), encoding="utf-8")
    return report


def _verify_exp10_step_parity(step: int, shard: int, crops: list, exp10_steps_stream) -> None:
    line = next(exp10_steps_stream)
    ref = json.loads(line)
    if ref["step"] != step or ref["shard"] != shard or ref["crops"] != crops:
        raise ValueError(f"Crop parity mismatch vs Exp10 at step {step}")


def run_smoke_test(cfg: dict, roster: dict, verify_dev_cache: bool = False) -> dict:
    runtime = setup_deterministic_cuda(cfg["seed"])
    archive = resolve_archive(cfg, roster)
    exp10_steps_path = EXP10_RUN_DIR / "steps.jsonl"
    if file_hash(exp10_steps_path) != cfg["expected_exp10_step_log_sha256"]:
        raise ValueError("Exp10 steps.jsonl SHA-256 mismatch")

    dev_refs = verify_cache(roster["development"]) if verify_dev_cache else {"skipped_in_smoke": True}
    record = provenance(cfg, dev_refs, runtime, "smoke")

    temp_root = Path(mkdtemp(prefix="exp18b_smoke_", dir=EXP18B_DIR))
    try:
        device = torch.device("cuda")
        plan = roster["shard_plan"]
        frames = {k: (n, None) for k, n in plan["frames_by_uuid"].items()}
        first_group, first_addrs = sample_position(
            plan["shards"], frames, SEGMENT, cfg["seed"], 0, 4, plan["updates_per_shard"]
        )
        song_uuid = first_addrs[0][0]
        song_meta = roster["train"][song_uuid]

        with RestrictedArchive(archive, {song_uuid: song_meta}) as arc, Shard(temp_root, plan["budget_bytes"]) as shard:
            staged = shard.stage(arc, song_meta)
            if staged["frames"] != frames[song_uuid][0]:
                raise ValueError("Smoke song frame length mismatch")
            with shard.reader(song_uuid) as read_song:
                crops_4 = []
                for step_idx in range(4):
                    mix_list, voc_list = [], []
                    for b_idx in range(4):
                        _, offset = sample_position(
                            plan["shards"], frames, SEGMENT, cfg["seed"], step_idx, 4, plan["updates_per_shard"]
                        )[1][b_idx]
                        max_off = staged["frames"] - SEGMENT
                        mix, voc, _ = read_song(min(offset, max_off), SEGMENT)
                        mix_list.append(mix.T)
                        voc_list.append(voc.T)
                    crops_4.append(
                        tuple(torch.from_numpy(np.stack(rows)).cuda() for rows in (mix_list, voc_list))
                    )

        with exp10_steps_path.open(encoding="utf-8") as exp10_stream:
            for step_idx in range(4):
                grp, addrs = sample_position(
                    plan["shards"], frames, SEGMENT, cfg["seed"], step_idx, 4, plan["updates_per_shard"]
                )
                _verify_exp10_step_parity(step_idx + 1, grp, [[k, o] for k, o in addrs], exp10_stream)

        torch.cuda.reset_peak_memory_stats()
        step_times = []
        losses = []
        lrs = []
        ema_decays = []
        ckpt_dir = temp_root / "ckpt_test"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store, sdpa_kernel(BACKENDS):
            run = Experiment18B(cfg, store.identity, device)
            init_sha = run.initial_model_sha256
            write_json(ckpt_dir / "run.json", record)
            for idx, batch in enumerate(crops_4):
                t0 = perf_counter()
                m = run.update(batch)
                torch.cuda.synchronize()
                step_times.append(perf_counter() - t0)
                if not math.isfinite(m["loss"]) or not math.isfinite(m["gradient_l2"]):
                    raise RuntimeError(f"Non-finite smoke step {idx + 1}: {m}")
                losses.append(m["loss"])
                lrs.append(m["lr"])
                ema_decays.append(m["ema_decay"])
                if run.step == 2:
                    run.record(
                        {
                            "raw": {
                                "artist_macro": {
                                    "vocal_sdr_db": 0.0,
                                    "instrumental_sdr_db": 0.0,
                                    "v_side_sdr_db": 0.0,
                                    "i_side_sdr_db": 0.0,
                                    "abs_vocal_bleed_coeff": 0.1,
                                }
                            },
                            "ema": {
                                "artist_macro": {
                                    "vocal_sdr_db": 0.0,
                                    "instrumental_sdr_db": 0.0,
                                    "v_side_sdr_db": 0.0,
                                    "i_side_sdr_db": 0.0,
                                    "abs_vocal_bleed_coeff": 0.1,
                                }
                            },
                        }
                    )
                    store.commit(run.state())
            uninterrupted_digest = model_digest(run.raw.model)
            uninterrupted_ema_digest = ema_digest(run.ema)
            mem = memory_stats()
            if mem["peak_reserved_gib"] > cfg["memory_guard_gib"]:
                raise RuntimeError(f"Peak reserved VRAM {mem['peak_reserved_gib']:.3f} GiB exceeds guard")

        seed_all(cfg["seed"], deterministic=True)
        with Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store, sdpa_kernel(BACKENDS):
            resumed = Experiment18B(cfg, store.identity, device)
            resumed.restore(store.recover())
            for batch in crops_4[2:]:
                resumed.update(batch)
            resumed_digest = model_digest(resumed.raw.model)
            resumed_ema_digest = ema_digest(resumed.ema)
            if resumed_digest != uninterrupted_digest:
                raise RuntimeError(f"Resume raw parity mismatch: {resumed_digest} != {uninterrupted_digest}")
            if resumed_ema_digest != uninterrupted_ema_digest:
                raise RuntimeError(f"Resume EMA parity mismatch: {resumed_ema_digest} != {uninterrupted_ema_digest}")

        mean_step_s = float(np.mean(step_times[1:]))
        est_train_hours = (mean_step_s * cfg["pilot_steps"]) / 3600.0
        est_val_hours = 0.40
        return {
            "initial_model_sha256": init_sha,
            "model_parameters": sum(p.numel() for p in run.raw.model.parameters()),
            "staged_song_uuid": song_uuid,
            "first_shard_group": first_group,
            "step_times_s": step_times,
            "mean_warm_step_s": mean_step_s,
            "losses": losses,
            "lrs": lrs,
            "ema_decays": ema_decays,
            "peak_allocated_gib": mem["peak_allocated_gib"],
            "peak_reserved_gib": mem["peak_reserved_gib"],
            "resume_parity_sha256": resumed_digest,
            "resume_ema_parity_sha256": resumed_ema_digest,
            "estimated_6k_train_hours": est_train_hours,
            "estimated_6k_total_hours": est_train_hours + est_val_hours,
        }
    finally:
        if temp_root.exists():
            for item in temp_root.rglob("*"):
                try:
                    os.chmod(item, stat.S_IREAD | stat.S_IWRITE)
                except OSError:
                    pass
            shutil.rmtree(temp_root, ignore_errors=True)
        if temp_root.exists():
            raise RuntimeError(f"Failed to clean temporary smoke directory: {temp_root}")


def run_preflight(cfg: dict, roster: dict) -> dict:
    dev_refs = verify_cache(roster["development"])
    smoke = run_smoke_test(cfg, roster, verify_dev_cache=True)
    first_dev_uuid = next(iter(roster["development"]))
    device = torch.device("cuda")
    seed_all(cfg["seed"], deterministic=True)
    model = SeparatorV2B(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    with open_references(roster["development"], first_dev_uuid) as refs:
        vocals, inst = (np.ascontiguousarray(r.T) for r in refs)
    mix = vocals + inst
    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast("cuda", enabled=False):
        chunk = torch.from_numpy(chunk_batch(mix, [0], SEGMENT)).to(device)
        pred_v, pred_i = model(chunk)
        residual = float((pred_v + pred_i - chunk).abs().max().item())
    report = {
        "generated_utc": utc_now(),
        "development_cache_count": len(dev_refs),
        "song0_uuid": first_dev_uuid,
        "song0_mixture_residual": residual,
        "smoke": smoke,
    }
    write_json(EXP18B_DIR / "preflight_report.json", report)
    return report


def train(out: Path, resume: bool, max_steps: int) -> None:
    config, roster = bind()
    runtime = setup_deterministic_cuda(config["seed"])
    archive = resolve_archive(config, roster)
    refs = verify_cache(roster["development"])
    record = provenance(config, refs, runtime, "pilot")
    exp10_steps_path = EXP10_RUN_DIR / "steps.jsonl"
    if file_hash(exp10_steps_path) != config["expected_exp10_step_log_sha256"]:
        raise ValueError("Exp10 steps.jsonl SHA-256 mismatch")

    if not resume:
        out.mkdir(exist_ok=False, parents=True)
    interval = int(config["checkpoint_every"])
    with Store(out, record["identity"], interval, int(config["t_max"])) as store, sdpa_kernel(BACKENDS):
        run = Experiment18B(config, store.identity, torch.device("cuda"))
        state = open_state(store, record, run, resume)
        if state is not None:
            run.restore(state)
            del state
        log_path = out / "steps.jsonl"
        replay_log(log_path, run.step)

        with BatchSource(archive, out, roster, config["seed"]) as data, exp10_steps_path.open(encoding="utf-8") as exp10_stream:
            for _ in range(run.step):
                next(exp10_stream)
            while run.step < max_steps and not (run.history and run.history[-1]["selection"]["stop"]):
                group, addresses, batch = data.batch(run.step)
                _verify_exp10_step_parity(run.step + 1, group, [[k, o] for k, o in addresses], exp10_stream)
                started = perf_counter()
                with track_compute_failure(out, run.step + 1, "update"):
                    metrics = run.update(batch)
                    free = memory_stats()
                    if free["peak_reserved_gib"] > config["memory_guard_gib"]:
                        raise RuntimeError("CUDA memory guard exceeded")
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(
                        json.dumps(
                            {
                                "step": run.step,
                                "seconds": perf_counter() - started,
                                "crops": addresses,
                                "shard": group,
                                **metrics,
                                **free,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                del batch
                if run.step % interval == 0:
                    with track_compute_failure(out, run.step, "validation"):
                        run.record(run.validate(roster["development"]))
                        if memory_stats()["peak_reserved_gib"] > config["memory_guard_gib"]:
                            raise RuntimeError("CUDA memory guard exceeded during validation")
                    store.commit(run.state())
                    row = run.history[-1]
                    scores = {name: arm["artist_macro"] for name, arm in row["validation"].items()}
                    print(f"Update {run.step} {scores} {row['selection']}", flush=True)
                elif run.step % 100 == 0:
                    print(
                        f"Update {run.step} loss={metrics['loss']:.5f} lr={metrics['lr']:.2e} ema_decay={metrics['ema_decay']:.5f}",
                        flush=True,
                    )

        reason = "pilot_boundary" if run.step == config["pilot_steps"] else ("max_updates" if run.step == config["t_max"] else "early_stop")
        selection = run.history[-1]["selection"] if run.history else {}
        status = qualification_status(selection)
        write_json(
            out / "completion.json",
            {"step": run.step, "reason": reason, "selection": selection, "qualification_status": status},
        )
        if run.step >= config["pilot_steps"] and any(r["step"] == config["pilot_steps"] for r in run.history):
            report = generate_pilot_report(out, config, roster["development"])
            print(f"EXP18B PILOT DECISION: {report['gate_evaluation']['decision']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke-test", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--authorize-pilot", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg, roster = bind()
    if args.smoke_test:
        res = run_smoke_test(cfg, roster, verify_dev_cache=False)
        print(json.dumps(res, indent=2), flush=True)
    elif args.preflight:
        res = run_preflight(cfg, roster)
        print(json.dumps(res, indent=2), flush=True)
    else:
        out = args.out.resolve()
        if out.parent != (EXP18B_DIR / "runs").resolve():
            parser.error("Pilot outputs must be direct children of exp18b_separator_v2/runs")
        max_steps = cfg["pilot_steps"] if args.max_steps is None else args.max_steps
        train(out, args.resume, max_steps)


if __name__ == "__main__":
    main()
