"""Exp21 training runner: validated Exp20 engine scaled to multi-dataset cache with 6k pilot -> 36k resumability."""
import sys

sys.dont_write_bytecode = True

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import platform
import re
import subprocess
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

EXP21_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP21_DIR.parent
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
EXP19_DIR = REPO_ROOT / "exp19_data_aug"

for _p in (str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cache_exp21 import (
    RestrictedMusdbArchive,
    build_exp21_cache,
    extract_blocked_sets,
    musdb_song_id,
    resolve_moisesdb_archive,
    resolve_musdb_archive,
    write_song_npy_atomic,
)
from checkpoint import (
    EMA,
    atomic_file,
    capture_rng,
    file_hash,
    qualification_status,
    read_json,
    restore_rng,
    write_json,
)
from chunking import OverlapAdd, chunk_batch, chunk_starts
from data import RestrictedArchive, load_roster, open_references, verify_cache
from data_exp21 import (
    Exp21DataLoader,
    compute_song_index_entry_exp21,
    normalize_artist_key,
    open_readonly_train_cache_exp21,
    rmtree_force,
    summarize_dataset_sampling_balance,
    verify_train_cache_exp21,
)
from loader import RATE, Shard
from loss_candidates import WEIGHTS as LOSS_CANDIDATE_WEIGHTS, get_loss
from metrics import compute_framewise_metrics
from model_exp20 import MASK_CAP, MASK_DENOM_SQ, RMS_ANCHOR, RMS_FLOOR, SeparatorExp20
from scratch_model import SEGMENT, seed_all
from scratch_train import ExactRun, model_digest
from selection import decision
from validation import METRICS as EXP10_METRICS, energy, side_sdr

BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
CONFIG_PATH = EXP21_DIR / "config_exp21.json"
DEFAULT_RUN_DIR = EXP21_DIR / "runs" / "exp21_seed909"
EXP10_RUN_DIR = EXP10_DIR / "runs" / "exp10_seed909"
EXP19_HISTORY_PATH = EXP19_DIR / "runs" / "exp19_seed909" / "validation_history.json"
EXP20_HISTORY_PATH = EXP20_DIR / "runs" / "exp20_seed909" / "validation_history.json"
FAILURE_LOG = "first_compute_failure.json"
GIB = 1024**3
EPS = 1e-8
SUNNYSIDEUP_SPARSE_UUID = "8a6c9c1f-4865-404f-a805-1949de36a33c"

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
    if cfg.get("t_max") != 36000 or cfg["scheduler"]["T_max"] != 36000:
        raise ValueError("Expected T_max=36000")
    if cfg["scheduler"].get("name") != "CosineAnnealingLR" or float(cfg["scheduler"].get("eta_min", -1)) != 3e-5:
        raise ValueError("Scheduler mismatch with Exp10/Exp20 cosine schedule")
    if cfg.get("loss_objective") != "normalized_mse_bleed":
        raise ValueError(f"Expected normalized_mse_bleed, got {cfg.get('loss_objective')!r}")
    if cfg.get("loss_weights") != EXP10_LOSS_WEIGHTS:
        raise ValueError("config_exp21.json loss_weights mismatch with Exp10 normalized_mse_bleed")
    m_cfg = cfg.get("model_exp20", {})
    if (
        float(m_cfg.get("rms_anchor", -1)) != RMS_ANCHOR
        or float(m_cfg.get("rms_floor", -1)) != RMS_FLOOR
        or float(m_cfg.get("mask_cap", -1)) != MASK_CAP
        or float(m_cfg.get("mask_denom_sq", -1)) != MASK_DENOM_SQ
    ):
        raise ValueError("config_exp21.json model_exp20 constants mismatch with model_exp20.py")
    return cfg


def bind(cfg: dict | None = None) -> tuple[dict, dict]:
    config = load_config() if cfg is None else cfg
    roster = load_roster()
    exp10_cfg = read_json(EXP10_DIR / "config.json")
    exp10_settings = exp10_cfg["exp09_settings"]
    if exp10_cfg["initial_model_sha256"] != config["expected_initial_model_sha256"]:
        raise ValueError("Exp10 initial_model_sha256 differs from config_exp21.json")
    if exp10_settings["loss"] != config["loss_weights"]:
        raise ValueError("Exp10 loss weights differ from config_exp21.json")
    if exp10_settings["microbatch"] != config["batch_size"]:
        raise ValueError("Batch size differs from Exp10")
    if exp10_settings["accumulation"] != config["accumulation"]:
        raise ValueError("Accumulation differs from Exp10")
    if exp10_settings["optimizer"] != config["optimizer"]:
        raise ValueError("Optimizer settings differ from Exp10")
    if exp10_cfg["scheduler"]["name"] != config["scheduler"]["name"] or exp10_cfg["scheduler"]["eta_min"] != config["scheduler"]["eta_min"]:
        raise ValueError("Scheduler base settings differ from Exp10")
    if exp10_cfg["ema_decay"] != config["ema_decay"]:
        raise ValueError("EMA decay differs from Exp10")
    if exp10_cfg["roster_sha256"] != config["expected_roster_sha256"]:
        raise ValueError("Exp10 roster_sha256 differs from config_exp21.json")
    if config["validation"] != exp10_cfg["validation"]:
        raise ValueError("Validation settings differ from Exp10")
    if config["selection"] != exp10_cfg["selection"]:
        raise ValueError("Selection guardrails differ from Exp10")
    return config, roster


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


def provenance(config: dict, references: dict, runtime: dict, mode: str, cache_summary: dict | None = None) -> dict:
    inputs = [
        CONFIG_PATH,
        EXP21_DIR / "build_cache_exp21.py",
        EXP21_DIR / "data_exp21.py",
        EXP21_DIR / "train_exp21.py",
        EXP20_DIR / "model_exp20.py",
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
        "initialization": "random initialization from seed 909",
        "model": "SeparatorExp20 (zero-parameter RMS-equivariant cap-4.0 wrapper on Exp10 Separator)",
        "model_exp20": config["model_exp20"],
        "loss_objective": config["loss_objective"],
        "loss_weights": config["loss_weights"],
        "t_max": config["t_max"],
        "scheduler": config["scheduler"],
        "ema_decay": config["ema_decay"],
        "data_exp21": config["data_exp21"],
        "validation_weights": ["raw", "ema"],
        "stopping_weights": "ema",
        "initial_model_sha256": config["expected_initial_model_sha256"],
        "files_sha256": files_sha,
        "development_cache": references,
        "train_cache": cache_summary,
        "runtime": runtime,
    }
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"identity": identity, "mode": mode, **payload}


def ema_digest(ema: EMA) -> str:
    h = hashlib.sha256()
    for key in sorted(ema.weights):
        h.update(key.encode())
        h.update(ema.weights[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def should_validate_step(
    step: int,
    pilot_steps: int = 6000,
    pilot_every: int = 1000,
    long_every: int = 2000,
) -> bool:
    if step <= 0:
        return False
    if step <= pilot_steps:
        return (step % pilot_every) == 0
    return (step % long_every) == 0


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.stem}_{os.getpid()}.pt")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_text_write(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp_{path.name}_{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class Exp21CheckpointStore:
    """Atomic checkpoint store supporting pilot (1k) -> long-run (2k) cadence, best_ema.pt, and 6k milestones."""

    def __init__(self, root: Path, identity: str, *, milestone_every: int = 6000):
        self.root = Path(root)
        self.identity = str(identity)
        self.milestone_every = int(milestone_every)
        self.checkpoints_dir = self.root / "checkpoints"

    def published(self) -> bool:
        return (self.root / "latest.pt").is_file()

    def recover(self) -> dict:
        latest_path = self.root / "latest.pt"
        if not latest_path.is_file():
            raise FileNotFoundError(f"No checkpoint found at {latest_path}")
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state.get("identity") != self.identity:
            raise ValueError("Checkpoint identity mismatch")
        step = int(state["step"])
        if step != int(state["ema"]["updates"]) or step != int(state["scheduler"]["last_epoch"]):
            raise ValueError("Checkpoint step / EMA / scheduler state mismatch")
        return state

    def commit(self, state: dict) -> None:
        if state.get("identity") != self.identity:
            raise ValueError("State identity does not match Exp21CheckpointStore")
        step = int(state["step"])
        history = list(state.get("history", []))
        steps = [int(row["step"]) for row in history]
        if steps != sorted(steps) or len(steps) != len(set(steps)):
            raise ValueError("Validation history steps must be strictly increasing")
        if step > 0 and (not steps or steps[-1] != step):
            raise ValueError(f"Expected validation history to end at step {step}, got {steps[-1] if steps else None}")

        best_ema_meta = None
        for row in history:
            ema_macro = row["validation"]["ema"]["artist_macro"]
            score = float(ema_macro["vocal_sdr_db"])
            if best_ema_meta is None or score > best_ema_meta["vocal_sdr_db"]:
                best_ema_meta = {
                    "step": int(row["step"]),
                    "vocal_sdr_db": score,
                }

        full_payload = {
            "identity": self.identity,
            "step": step,
            "raw_model": state["raw_model"],
            "optimizer": state["optimizer"],
            "scheduler": state["scheduler"],
            "ema": state["ema"],
            "rng": state["rng"],
            "history": history,
            "best_ema": best_ema_meta,
        }
        _atomic_torch_save(self.root / "latest.pt", full_payload)

        if step > 0 and best_ema_meta is not None and best_ema_meta["step"] == step:
            latest_row = history[-1]
            _atomic_torch_save(
                self.root / "best_ema.pt",
                {
                    "identity": self.identity,
                    "step": step,
                    "weights_type": "ema",
                    "ema": state["ema"],
                    "weights": state["ema"]["weights"],
                    "artist_macro": latest_row["validation"]["ema"]["artist_macro"],
                    "selection": latest_row["selection"],
                },
            )

        if step > 0 and history:
            latest_sel = history[-1]["selection"]
            for alias in ("best_overall", "best_qualified"):
                pick = latest_sel.get(alias)
                if pick is not None and int(pick["step"]) == step:
                    w_name = pick["weights"]
                    w_state = state["ema"]["weights"] if w_name == "ema" else state["raw_model"]
                    _atomic_torch_save(
                        self.root / f"{alias}.pt",
                        {
                            "identity": self.identity,
                            "step": step,
                            "weights_type": w_name,
                            "weights": w_state,
                            "selection": latest_sel,
                        },
                    )

        if step > 0 and self.milestone_every > 0 and (step % self.milestone_every) == 0:
            _atomic_torch_save(self.checkpoints_dir / f"milestone_step_{step:06d}.pt", full_payload)

        write_json(self.root / "validation_history.json", history)
        milestones = (
            sorted(p.name for p in self.checkpoints_dir.glob("milestone_step_*.pt"))
            if self.checkpoints_dir.is_dir()
            else []
        )
        write_json(
            self.root / "checkpoint_index.json",
            {
                "identity": self.identity,
                "latest_step": step,
                "best_ema": best_ema_meta,
                "milestones": milestones,
                "updated_utc": utc_now(),
            },
        )


def song_metrics_exp21(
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


def artist_macro_exp21(rows: list[dict], metrics: tuple[str, ...] = EXTENDED_METRICS) -> dict[str, float]:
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
def evaluate_exp21(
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
                **song_metrics_exp21(mix, vocals, instrumental, pred_v, mix - pred_v),
            }
        )
    return {"songs": rows, "artist_macro": artist_macro_exp21(rows)}


class Experiment21:
    """Exp21 training runner (SeparatorExp20 + untouched normalized_mse_bleed, AdamW, CosineAnnealingLR T_max=36000, EMA 0.999)."""

    def __init__(self, config: dict, identity: str, device: torch.device):
        self.config = config
        self.identity = identity
        self.device = device
        seed_all(int(config["seed"]), deterministic=torch.are_deterministic_algorithms_enabled())
        model = SeparatorExp20(checkpoint_blocks=bool(config["activation_checkpointing"])).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        if n_params != int(config["expected_model_parameters"]):
            raise RuntimeError(f"Parameter count mismatch: {n_params} != {config['expected_model_parameters']}")
        digest = model_digest(model)
        if digest != config["expected_initial_model_sha256"]:
            raise RuntimeError(f"Initial model SHA-256 mismatch: {digest} != {config['expected_initial_model_sha256']}")
        self.initial_model_sha256 = digest
        self.weights = dict(config["loss_weights"])
        self.raw = ExactRun(
            model,
            self.weights,
            int(config["seed"]),
            device.type == "cuda",
            lr=float(config["optimizer"]["lr"]),
            total=int(config["t_max"]),
            objective_fn=get_loss(config["loss_objective"]),
            objective_name=config["loss_objective"],
        )
        self.ema = EMA(model, float(config["ema_decay"]))
        self.history: list[dict] = []

    @property
    def step(self) -> int:
        return self.raw.index

    def update(self, batch: tuple[torch.Tensor, torch.Tensor]) -> dict[str, float]:
        lr_applied = float(self.raw.optimizer.param_groups[0]["lr"])
        metrics = self.raw.step(*batch, accumulation=int(self.config.get("accumulation", 1)))
        self.ema.update(self.raw.model)
        for term in LOSS_TERM_NAMES:
            metrics[f"weighted_{term}"] = float(self.weights[term]) * float(metrics[term])
        metrics["grad_norm"] = float(metrics["gradient_l2"])
        metrics["lr_applied"] = lr_applied
        metrics["lr"] = float(self.raw.optimizer.param_groups[0]["lr"])
        metrics["ema_decay"] = float(self.ema.decay)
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
                        **evaluate_exp21(eval_model, development, self.device, ids, reference_loader=reference_loader),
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
        step = int(state["step"])
        if (
            state["identity"] != self.identity
            or step != int(state["ema"]["updates"])
            or step != int(state["scheduler"]["last_epoch"])
        ):
            raise ValueError("Checkpoint state does not match this experiment/update")
        self.raw.model.load_state_dict(state["raw_model"], strict=True)
        self.raw.optimizer.load_state_dict(state["optimizer"])
        self.raw.scheduler.load_state_dict(state["scheduler"])
        self.ema.load_state_dict(state["ema"])
        self.raw.index = step
        self.history = list(state["history"])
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


def open_state(store: Exp21CheckpointStore, record: dict, run: Experiment21, resume: bool):
    run_file = store.root / "run.json"
    if resume:
        if not store.published():
            raise ValueError(f"Cannot resume: no latest.pt found in {store.root}")
        if not run_file.is_file():
            raise ValueError("Committed checkpoint has no run.json provenance")
        old_rec = read_json(run_file)
        if old_rec.get("identity") != record.get("identity"):
            raise ValueError("Run source, configuration, reference data or environment changed")
        return store.recover()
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


def compare_against_baseline(exp21_val: dict, baseline_val: dict, development: dict, baseline_label: str) -> dict:
    shared_metrics = tuple(m for m, _ in COMPARISON_METRICS)
    arms_out = {}
    for arm_name in ("raw", "ema"):
        new_songs, new_artists, new_macro = _artist_means_for_arm(exp21_val[arm_name], development, shared_metrics)
        old_songs, old_artists, old_macro = _artist_means_for_arm(baseline_val[arm_name], development, shared_metrics)
        stats = {}
        for metric_key, higher in COMPARISON_METRICS:
            deltas_by_artist = {
                a: new_artists[a][metric_key] - old_artists[a][metric_key]
                for a in sorted(new_artists)
            }
            stats[metric_key] = {
                "exp21": new_macro[metric_key],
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
            "exp21_max_mixture_residual": worst_new_res,
            f"{baseline_label}_max_mixture_residual": worst_old_res,
        }
    return arms_out


def summarize_exp_comparison(
    exp21_val: dict,
    baseline_val: dict,
    development: dict,
    baseline_label: str,
    exp10_val: dict | None = None,
) -> dict:
    """Compare Exp21 vs baseline_label on 7-artist macro and sparse-vocal silence-bleed recovery (sunnysideup & 8a6c9c1f)."""
    macro_comp = compare_against_baseline(exp21_val, baseline_val, development, baseline_label)
    sparse_uuid = next(
        (u for u in sorted(development) if u == SUNNYSIDEUP_SPARSE_UUID or u.startswith("8a6c9c1f")),
        None,
    )
    sunnysideup_uuids = sorted(u for u, row in development.items() if row["artist_key"] == "sunnysideup")
    recovery_metrics = (
        "instrumental_sdr_db",
        "vocal_sdr_db",
        "v_side_sdr_db",
        "i_side_sdr_db",
        "abs_vocal_bleed_coeff",
        "inst_to_vocal_bleed_coeff",
    )

    recovery: dict[str, dict] = {}
    for arm_name in ("raw", "ema"):
        s21 = {r["uuid"]: r for r in exp21_val[arm_name]["songs"]}
        s_base = {r["uuid"]: r for r in baseline_val[arm_name]["songs"]}
        s10 = {r["uuid"]: r for r in exp10_val[arm_name]["songs"]} if exp10_val is not None else None
        arm_rec: dict[str, dict] = {}
        if sunnysideup_uuids:
            artist_summary = {}
            for key in recovery_metrics:
                v21 = [s21[u].get(key) for u in sunnysideup_uuids]
                vb = [s_base[u].get(key) for u in sunnysideup_uuids]
                if all(v is not None and math.isfinite(v) for v in v21) and all(
                    v is not None and math.isfinite(v) for v in vb
                ):
                    m21 = float(np.mean(v21))
                    mb = float(np.mean(vb))
                    entry = {"exp21": m21, baseline_label: mb, f"delta_vs_{baseline_label}": m21 - mb}
                    if s10 is not None:
                        v10 = [s10[u].get(key) for u in sunnysideup_uuids]
                        if all(v is not None and math.isfinite(v) for v in v10):
                            m10 = float(np.mean(v10))
                            entry["exp10"] = m10
                            entry["delta_vs_exp10"] = m21 - m10
                    artist_summary[key] = entry
            arm_rec["sunnysideup_artist"] = {"song_count": len(sunnysideup_uuids), "metrics": artist_summary}

        if sparse_uuid is not None:
            song_summary = {}
            for key in recovery_metrics:
                v21 = s21[sparse_uuid].get(key)
                vb = s_base[sparse_uuid].get(key)
                if v21 is not None and vb is not None and math.isfinite(v21) and math.isfinite(vb):
                    entry = {
                        "exp21": float(v21),
                        baseline_label: float(vb),
                        f"delta_vs_{baseline_label}": float(v21 - vb),
                    }
                    if s10 is not None:
                        v10 = s10[sparse_uuid].get(key)
                        if v10 is not None and math.isfinite(v10):
                            entry["exp10"] = float(v10)
                            entry["delta_vs_exp10"] = float(v21 - v10)
                    song_summary[key] = entry
            arm_rec["sparse_song_8a6c9c1f"] = {"uuid": sparse_uuid, "metrics": song_summary}
        recovery[arm_name] = arm_rec

    return {
        f"macro_vs_{baseline_label}": macro_comp,
        "silence_bleed_recovery": recovery,
    }


def evaluate_pilot_gates(
    exp21_val: dict,
    exp10_val: dict,
    development: dict,
    gates_cfg: dict,
    clean_compute_history: bool = True,
) -> dict:
    comp = compare_against_baseline(exp21_val, exp10_val, development, "exp10")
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


def _render_baseline_section(lines: list[str], title: str, comp_obj: dict, baseline_label: str) -> None:
    lines += [f"## {title}", ""]
    macro = comp_obj[f"macro_vs_{baseline_label}"]
    for arm in ("raw", "ema"):
        m = macro[arm]["metrics"]
        lines += [
            f"### {arm.upper()} Macro vs {baseline_label.upper()}",
            "",
            f"| Metric | Exp21 | {baseline_label.upper()} | Delta | Exact p (2-sided) | Artists Improved |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, _ in COMPARISON_METRICS:
            row = m[key]
            lines.append(
                f"| {key} | {row['exp21']:.4f} | {row[baseline_label]:.4f} | {row['delta']:+.4f} | "
                f"{row['exact_p_two_sided']:.6f} | {row['artists_improved']}/7 |"
            )
        lines.append("")

    lines += [f"### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`) vs {baseline_label.upper()}", ""]
    rec = comp_obj["silence_bleed_recovery"]
    dkey = f"delta_vs_{baseline_label}"
    for arm in ("raw", "ema"):
        arm_rec = rec.get(arm, {})
        if "sunnysideup_artist" in arm_rec:
            am = arm_rec["sunnysideup_artist"]["metrics"]
            inst_a = am.get("instrumental_sdr_db")
            voc_a = am.get("vocal_sdr_db")
            if inst_a and voc_a:
                lines.append(
                    f"- **{arm.upper()} `sunnysideup` ({arm_rec['sunnysideup_artist']['song_count']} songs)**: "
                    f"Inst SDR {inst_a['exp21']:.4f} dB (vs {baseline_label.upper()} {inst_a[baseline_label]:.4f}, "
                    f"delta {inst_a[dkey]:+.4f} dB), "
                    f"Vocal SDR {voc_a['exp21']:.4f} dB (vs {baseline_label.upper()} {voc_a[baseline_label]:.4f}, "
                    f"delta {voc_a[dkey]:+.4f} dB)"
                )
        if "sparse_song_8a6c9c1f" in arm_rec:
            sm = arm_rec["sparse_song_8a6c9c1f"]["metrics"]
            inst_s = sm.get("instrumental_sdr_db")
            voc_s = sm.get("vocal_sdr_db")
            if inst_s and voc_s:
                lines.append(
                    f"- **{arm.upper()} `{arm_rec['sparse_song_8a6c9c1f']['uuid']}`**: "
                    f"Inst SDR {inst_s['exp21']:.4f} dB (vs {baseline_label.upper()} {inst_s[baseline_label]:.4f}, "
                    f"delta {inst_s[dkey]:+.4f} dB), "
                    f"Vocal SDR {voc_s['exp21']:.4f} dB (vs {baseline_label.upper()} {voc_s[baseline_label]:.4f}, "
                    f"delta {voc_s[dkey]:+.4f} dB)"
                )
    lines.append("")


def _render_pilot_markdown(report: dict) -> str:
    gate = report["gate_evaluation"]
    lines = [
        "# EXP21 Expanded Multi-Dataset Step-6,000 Pilot Report",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        f"Decision: **{gate['decision']}**",
        f"Reason: {gate['reason']}",
        "",
        "## Step-6,000 vs Exp10 (Primary GO/NO-GO Gates, 7-Artist Macro, 128-Permutation Exact p-value)",
        "",
    ]
    for arm in ("raw", "ema"):
        comp = gate["comparison_vs_exp10"][arm]
        m = comp["metrics"]
        lines += [
            f"### {arm.upper()} (Vocal SDR Improved: {m['vocal_sdr_db']['artists_improved']}/7 artists, "
            f"Joint V-Side + Bleed Improved: {comp['joint_v_side_and_bleed_count']}/7 artists)",
            "",
            "| Metric | Exp21 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, _ in COMPARISON_METRICS:
            row = m[key]
            loao = f"[{row['loao_min']:+.4f}, {row['loao_max']:+.4f}]"
            lines.append(
                f"| {key} | {row['exp21']:.4f} | {row['exp10']:.4f} | {row['delta']:+.4f} | "
                f"{row['hodges_lehmann_delta']:+.4f} | {row['exact_p_two_sided']:.6f} | {loao} | "
                f"{row['artists_improved']}/7 |"
            )
        lines.append("")

    if report.get("comparison_vs_exp20") is not None:
        _render_baseline_section(
            lines,
            "Step-6,000 vs Exp20 (Direct 60-Song vs Expanded-Data Delta)",
            report["comparison_vs_exp20"],
            "exp20",
        )
    if report.get("comparison_vs_exp19") is not None:
        _render_baseline_section(
            lines,
            "Step-6,000 vs Exp19 (Macro & Sparse-Vocal Silence-Bleed Recovery)",
            report["comparison_vs_exp19"],
            "exp19",
        )
    return "\n".join(lines)


def generate_pilot_report(
    run_dir: Path,
    config: dict,
    development: dict,
    *,
    exp10_history_path: Path | None = None,
    exp20_history_path: Path | None = None,
    exp19_history_path: Path | None = None,
) -> dict:
    history = read_json(run_dir / "validation_history.json")
    step6k = next((r for r in history if r["step"] == config["pilot_steps"]), None)
    if step6k is None:
        raise ValueError(f"Step {config['pilot_steps']} validation entry not found in {run_dir}")

    exp10_hist_path = EXP10_RUN_DIR / "validation_history.json" if exp10_history_path is None else Path(exp10_history_path)
    if exp10_history_path is None and file_hash(exp10_hist_path) != config["expected_exp10_validation_history_sha256"]:
        raise ValueError("Exp10 validation_history.json SHA-256 mismatch")
    exp10_6k = next(r["validation"] for r in read_json(exp10_hist_path) if r["step"] == config["pilot_steps"])

    clean_compute = not (run_dir / FAILURE_LOG).exists()
    gate_eval = evaluate_pilot_gates(
        step6k["validation"],
        exp10_6k,
        development,
        config["pilot_gates_step_6000"],
        clean_compute_history=clean_compute,
    )

    comp_exp20 = None
    p20 = EXP20_HISTORY_PATH if exp20_history_path is None else Path(exp20_history_path)
    if p20.is_file() and (exp20_history_path is not None or file_hash(p20) == config["expected_exp20_validation_history_sha256"]):
        exp20_6k = next((r["validation"] for r in read_json(p20) if r["step"] == config["pilot_steps"]), None)
        if exp20_6k is not None:
            comp_exp20 = summarize_exp_comparison(step6k["validation"], exp20_6k, development, "exp20", exp10_val=exp10_6k)

    comp_exp19 = None
    p19 = EXP19_HISTORY_PATH if exp19_history_path is None else Path(exp19_history_path)
    if p19.is_file() and (exp19_history_path is not None or file_hash(p19) == config["expected_exp19_validation_history_sha256"]):
        exp19_6k = next((r["validation"] for r in read_json(p19) if r["step"] == config["pilot_steps"]), None)
        if exp19_6k is not None:
            comp_exp19 = summarize_exp_comparison(step6k["validation"], exp19_6k, development, "exp19", exp10_val=exp10_6k)

    report = {
        "generated_utc": utc_now(),
        "step": config["pilot_steps"],
        "t_max": config["t_max"],
        "loss_objective": config["loss_objective"],
        "loss_weights": config["loss_weights"],
        "exp21_step_6000": step6k["validation"],
        "gate_evaluation": gate_eval,
        "comparison_vs_exp20": comp_exp20,
        "comparison_vs_exp19": comp_exp19,
    }
    md_text = _render_pilot_markdown(report)
    write_json(run_dir / "EXP21_PILOT_RESULTS.json", report)
    _atomic_text_write(run_dir / "EXP21_PILOT_REPORT.md", md_text)
    if run_dir.resolve() == DEFAULT_RUN_DIR.resolve():
        write_json(EXP21_DIR / "EXP21_PILOT_RESULTS.json", report)
        _atomic_text_write(EXP21_DIR / "EXP21_PILOT_REPORT.md", md_text)
    return report


def write_live_progress_report(run_dir: Path, config: dict, history: list[dict], target_steps: int) -> None:
    best_ema_step = None
    best_ema_vocal = -float("inf")
    for row in history:
        v = float(row["validation"]["ema"]["artist_macro"]["vocal_sdr_db"])
        if v > best_ema_vocal:
            best_ema_vocal = v
            best_ema_step = int(row["step"])

    ckpt_dir = run_dir / "checkpoints"
    milestones = sorted(p.name for p in ckpt_dir.glob("milestone_step_*.pt")) if ckpt_dir.is_dir() else []
    latest_step = int(history[-1]["step"]) if history else 0

    lines = [
        "# EXP21 Live Training Progress",
        "",
        f"Updated UTC: `{utc_now()}`",
        f"- Latest validated step: `{latest_step}` / `{target_steps}` (`T_max = {config['t_max']}`)",
        f"- Best EMA `vocal_sdr_db`: `{best_ema_vocal:.4f}` dB at step `{best_ema_step}`" if best_ema_step is not None else "- Best EMA: pending",
        f"- Saved 6k milestones: `{milestones}`",
        "",
        "| Step | Arm | Vocal SDR | Inst SDR | V-Side SDR | I-Side SDR | Abs Bleed |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        st = int(row["step"])
        for arm in ("raw", "ema"):
            m = row["validation"][arm]["artist_macro"]
            lines.append(
                f"| {st} | {arm.upper()} | {m['vocal_sdr_db']:.4f} | {m['instrumental_sdr_db']:.4f} | "
                f"{m['v_side_sdr_db']:.4f} | {m['i_side_sdr_db']:.4f} | {m['abs_vocal_bleed_coeff']:.5f} |"
            )
    _atomic_text_write(run_dir / "EXP21_PROGRESS.md", "\n".join(lines) + "\n")


def _select_smoke_moises_subset(roster: dict, n_songs: int = 3) -> tuple[dict, dict[str, int]]:
    train = roster["train"]
    frames_by_uuid = roster["shard_plan"]["frames_by_uuid"]
    ordered = sorted(train, key=lambda u: (int(frames_by_uuid[u]), u))
    selected = ordered[:n_songs]
    return {u: train[u] for u in selected}, {u: int(frames_by_uuid[u]) for u in selected}


def run_smoke_test(cfg: dict, roster: dict, verify_dev_cache: bool = False) -> dict:
    runtime = setup_deterministic_cuda(cfg["seed"])
    dev_refs = verify_cache(roster["development"]) if verify_dev_cache else {"skipped_in_smoke": True}

    moises_sub, moises_frames = _select_smoke_moises_subset(roster, n_songs=3)
    moises_zip = resolve_moisesdb_archive(cfg)
    musdb_zip = resolve_musdb_archive(cfg)
    rms_hop = int(cfg["data_exp21"].get("rms_hop_frames", 22050))
    vocal_thresh = float(cfg["data_exp21"].get("vocal_active_rms_threshold", 0.01))

    temp_root = Path(mkdtemp(prefix="exp21_smoke_"))
    try:
        cache_dir = temp_root / "cache_5"
        cache_dir.mkdir(parents=True, exist_ok=True)
        staging_root = temp_root / "staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        songs_idx: dict[str, dict] = {}

        with RestrictedArchive(moises_zip, moises_sub) as arc:
            for uuid in sorted(moises_sub):
                row = moises_sub[uuid]
                exp_f = int(moises_frames[uuid])
                npy_path = cache_dir / f"{uuid}.npy"
                with Shard(staging_root, budget_bytes=4 * GIB) as shard:
                    staged = shard.stage(arc, row)
                    src_path, staged_f = shard.songs[uuid]
                    if staged_f != exp_f or staged["frames"] != exp_f:
                        raise RuntimeError(f"Smoke MoisesDB frame mismatch for {uuid}")
                    src_path.replace(npy_path)
                songs_idx[uuid] = compute_song_index_entry_exp21(
                    npy_path,
                    uuid,
                    row["artist_key"],
                    exp_f,
                    "moisesdb_strict",
                    rms_hop_frames=rms_hop,
                    segment_frames=SEGMENT,
                    vocal_active_rms_threshold=vocal_thresh,
                )

        # Stage 1 short cropped MUSDB18-HQ train track (2 * SEGMENT frames for fast I/O)
        crop_frames = SEGMENT * 2
        with RestrictedMusdbArchive(musdb_zip) as marc:
            folder = marc.train_folders[0]
            artist_key = normalize_artist_key(folder.split(" - ", 1)[0])
            m_id = musdb_song_id(folder)
            voc_full, _ = sf.read(io.BytesIO(marc.read(f"train/{folder}/vocals.wav")), dtype="float32", always_2d=True)
            drm_full, _ = sf.read(io.BytesIO(marc.read(f"train/{folder}/drums.wav")), dtype="float32", always_2d=True)
            bas_full, _ = sf.read(io.BytesIO(marc.read(f"train/{folder}/bass.wav")), dtype="float32", always_2d=True)
            oth_full, _ = sf.read(io.BytesIO(marc.read(f"train/{folder}/other.wav")), dtype="float32", always_2d=True)
            voc_crop = voc_full[:crop_frames].T.astype(np.float32)
            ins_crop = (drm_full[:crop_frames] + bas_full[:crop_frames] + oth_full[:crop_frames]).T.astype(np.float32)
            m_npy = cache_dir / f"{m_id}.npy"
            write_song_npy_atomic(m_npy, voc_crop, ins_crop)
            songs_idx[m_id] = compute_song_index_entry_exp21(
                m_npy,
                m_id,
                artist_key,
                crop_frames,
                "musdb18hq_train",
                rms_hop_frames=rms_hop,
                segment_frames=SEGMENT,
                vocal_active_rms_threshold=vocal_thresh,
                extra_meta={"source_track_name": f"train/{folder}"},
            )

        # Stage 1 explicit zero-vocal song (has_active_vocals == False)
        z_id = "musdb18hq_smoke_zero_vocal_00000000"
        t = np.arange(crop_frames, dtype=np.float32) / RATE
        z_voc = np.zeros((2, crop_frames), dtype=np.float32)
        z_ins = np.stack(
            [0.10 * np.sin(2.0 * np.pi * 110.0 * t), 0.08 * np.cos(2.0 * np.pi * 165.0 * t)],
            axis=0,
        ).astype(np.float32)
        z_npy = cache_dir / f"{z_id}.npy"
        write_song_npy_atomic(z_npy, z_voc, z_ins)
        songs_idx[z_id] = compute_song_index_entry_exp21(
            z_npy,
            z_id,
            "smokezerovocalartist",
            crop_frames,
            "musdb18hq_train",
            rms_hop_frames=rms_hop,
            segment_frames=SEGMENT,
            vocal_active_rms_threshold=vocal_thresh,
            extra_meta={"source_track_name": "train/Smoke Zero Vocal - Track"},
        )
        if songs_idx[z_id]["has_active_vocals"] is not False:
            raise RuntimeError("Expected zero-vocal smoke song to have has_active_vocals=False")

        write_json(
            cache_dir / "cache_index.json",
            {
                "schema": 1,
                "sample_rate": RATE,
                "segment_frames": SEGMENT,
                "rms_hop_frames": rms_hop,
                "num_songs": len(songs_idx),
                "num_artists": len({v["artist_key"] for v in songs_idx.values()}),
                "total_frames": sum(int(v["num_frames"]) for v in songs_idx.values()),
                "total_bytes": sum(int(v["bytes"]) for v in songs_idx.values()),
                "songs": songs_idx,
            },
        )
        cache_idx = verify_train_cache_exp21(cache_dir, rms_hop_frames=rms_hop, segment_frames=SEGMENT)
        cache_summary = {
            "num_songs": cache_idx["num_songs"],
            "num_artists": cache_idx["num_artists"],
            "total_frames": cache_idx["total_frames"],
            "total_bytes": cache_idx["total_bytes"],
        }
        record = provenance(cfg, dev_refs, runtime, "smoke", cache_summary=cache_summary)
        device = torch.device("cuda")

        with Exp21DataLoader(
            cache_dir,
            cache_idx,
            cfg["seed"],
            cfg["data_exp21"],
            batch_size=int(cfg["batch_size"]),
        ) as loader:
            probe_pure_inst = 0
            probe_paired = 0
            probe_cross = 0
            probe_musdb = 0
            probe_active = 0
            max_lin_err = 0.0
            max_peak = 0.0
            for probe_step in range(16):
                _, summary = loader.batch(probe_step, device=None)
                probe_pure_inst += summary["pure_inst_count"]
                probe_paired += summary["paired_count"]
                probe_cross += summary["cross_mix_count"]
                probe_musdb += summary["musdb_count"]
                probe_active += summary["vocal_active_count"]
                max_lin_err = max(max_lin_err, summary["max_linearity_err"])
                max_peak = max(max_peak, summary["max_mixture_peak"])
                for crop in summary["crops"]:
                    if crop["cross_mix"] and crop["vocal_uuid"] == z_id:
                        raise RuntimeError("Zero-vocal song was selected as cross_mix vocal donor!")
            if probe_pure_inst == 0 or probe_paired == 0 or probe_cross == 0 or probe_musdb == 0:
                raise RuntimeError(
                    f"Expected all modes and musdb in 64-draw smoke probe, got "
                    f"pure_inst={probe_pure_inst}, paired={probe_paired}, cross={probe_cross}, musdb={probe_musdb}"
                )
            if max_lin_err >= 1e-5 or max_peak > float(cfg["data_exp21"]["peak_limit"]) + 1e-6:
                raise RuntimeError(f"Augmentation invariant violated in smoke: err={max_lin_err}, peak={max_peak}")

            torch.cuda.reset_peak_memory_stats()
            step_times, losses, lrs, grad_norms = [], [], [], []
            ckpt_dir = temp_root / "ckpt_test"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            store = Exp21CheckpointStore(ckpt_dir, record["identity"], milestone_every=2)
            with sdpa_kernel(BACKENDS):
                run = Experiment21(cfg, store.identity, device)
                init_sha = run.initial_model_sha256
                write_json(ckpt_dir / "run.json", record)
                store.commit(run.state())
                for step_idx in range(4):
                    t0 = perf_counter()
                    batch, b_info = loader.batch(step_idx, device=device)
                    m = run.update(batch)
                    torch.cuda.synchronize()
                    step_times.append(perf_counter() - t0)
                    if not math.isfinite(m["loss"]) or not math.isfinite(m["gradient_l2"]):
                        raise RuntimeError(f"Non-finite smoke step {step_idx + 1}: {m}")
                    losses.append(m["loss"])
                    lrs.append(m["lr"])
                    grad_norms.append(m["gradient_l2"])
                    print(
                        f"Smoke step {run.step} loss={m['loss']:.5f} lr={m['lr']:.2e} {b_info['status_flags']}",
                        flush=True,
                    )
                    if run.step == 2:
                        dummy_macro = {
                            "vocal_sdr_db": 0.0,
                            "instrumental_sdr_db": 0.0,
                            "v_side_sdr_db": 0.0,
                            "i_side_sdr_db": 0.0,
                            "abs_vocal_bleed_coeff": 0.1,
                        }
                        run.record({"raw": {"artist_macro": dummy_macro}, "ema": {"artist_macro": dummy_macro}})
                        store.commit(run.state())
                uninterrupted_digest = model_digest(run.raw.model)
                uninterrupted_ema_digest = ema_digest(run.ema)
                mem = memory_stats()
                if mem["peak_reserved_gib"] > cfg["memory_guard_gib"]:
                    raise RuntimeError(f"Peak reserved VRAM {mem['peak_reserved_gib']:.3f} GiB exceeds guard")
                if not (ckpt_dir / "best_ema.pt").is_file() or not (ckpt_dir / "checkpoints" / "milestone_step_000002.pt").is_file():
                    raise RuntimeError("Missing best_ema.pt or milestone_step_000002.pt in smoke checkpoint test")

        seed_all(cfg["seed"], deterministic=True)
        with (
            Exp21DataLoader(
                cache_dir,
                cache_idx,
                cfg["seed"],
                cfg["data_exp21"],
                batch_size=int(cfg["batch_size"]),
            ) as resumed_loader,
            sdpa_kernel(BACKENDS),
        ):
            resumed = Experiment21(cfg, record["identity"], device)
            resumed.restore(Exp21CheckpointStore(ckpt_dir, record["identity"], milestone_every=2).recover())
            while resumed.step < 4:
                batch, _ = resumed_loader.batch(resumed.step, device=device)
                resumed.update(batch)
            resumed_digest = model_digest(resumed.raw.model)
            resumed_ema_digest = ema_digest(resumed.ema)
            if resumed_digest != uninterrupted_digest or resumed_ema_digest != uninterrupted_ema_digest:
                raise RuntimeError("Smoke resume parity mismatch (Raw or EMA)")

        mean_step_s = float(np.mean(step_times[1:]))
        return {
            "initial_model_sha256": init_sha,
            "model_parameters": sum(p.numel() for p in run.raw.model.parameters()),
            "smoke_songs": sorted(songs_idx),
            "probe_64_draws": {
                "pure_inst_count": probe_pure_inst,
                "paired_count": probe_paired,
                "cross_mix_count": probe_cross,
                "musdb_count": probe_musdb,
                "vocal_active_count": probe_active,
                "max_linearity_err": max_lin_err,
                "max_mixture_peak": max_peak,
            },
            "step_times_s": step_times,
            "mean_warm_step_s": mean_step_s,
            "losses": losses,
            "grad_norms": grad_norms,
            "lrs": lrs,
            "peak_allocated_gib": mem["peak_allocated_gib"],
            "peak_reserved_gib": mem["peak_reserved_gib"],
            "resume_parity_sha256": resumed_digest,
            "resume_ema_parity_sha256": resumed_ema_digest,
            "estimated_6k_train_hours": (mean_step_s * cfg["pilot_steps"]) / 3600.0,
            "estimated_36k_train_hours": (mean_step_s * cfg["t_max"]) / 3600.0,
        }
    finally:
        rmtree_force(temp_root)


def resolve_readonly_train_cache(cfg: dict, roster: dict, cache_dir_override: Path | None = None) -> tuple[Path, dict]:
    cache_dir = Path(cache_dir_override) if cache_dir_override is not None else Path(cfg["data_exp21"]["cache_dir"])
    manifest_path = REPO_ROOT / cfg["cache_build"]["moisesdb_manifest_relpath"]
    moises_manifest = read_json(manifest_path) if manifest_path.is_file() else {"recordings": []}
    blocked_uuids, blocked_artists = extract_blocked_sets(moises_manifest, roster)
    idx = open_readonly_train_cache_exp21(
        cache_dir,
        cfg["data_exp21"],
        segment_frames=int(cfg["segment_frames"]),
        blocked_uuids=blocked_uuids,
        blocked_artists=blocked_artists,
    )
    return cache_dir, idx


def run_preflight(cfg: dict, roster: dict, cache_dir_override: Path | None = None) -> dict:
    cache_dir, cache_idx = resolve_readonly_train_cache(cfg, roster, cache_dir_override=cache_dir_override)
    sampling_balance = summarize_dataset_sampling_balance(cache_idx["songs"])
    dev_refs = verify_cache(roster["development"])
    smoke = run_smoke_test(cfg, roster, verify_dev_cache=True)

    first_dev_uuid = next(iter(roster["development"]))
    device = torch.device("cuda")
    seed_all(cfg["seed"], deterministic=True)
    model = SeparatorExp20(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    with open_references(roster["development"], first_dev_uuid) as refs:
        vocals, inst = (np.ascontiguousarray(r.T) for r in refs)
    mix = vocals + inst
    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast("cuda", enabled=False):
        chunk = torch.from_numpy(chunk_batch(mix, [0], SEGMENT)).to(device)
        pred_v, pred_i = model(chunk)
        residual = float((pred_v + pred_i - chunk).abs().max().item())
    if residual > 2e-5 * max(1.0, float(np.abs(mix).max())):
        raise RuntimeError(f"Development mixture consistency check failed: {residual:.3e}")

    report = {
        "generated_utc": utc_now(),
        "train_cache_dir": str(cache_dir),
        "train_cache_readonly": True,
        "train_cache_songs": cache_idx["num_songs"],
        "train_cache_artists": cache_idx["num_artists"],
        "train_cache_hours": float(cache_idx["total_frames"] / RATE / 3600.0),
        "train_cache_bytes": cache_idx["total_bytes"],
        "sampling_weight_shares": sampling_balance,
        "development_cache_count": len(dev_refs),
        "song0_uuid": first_dev_uuid,
        "song0_mixture_residual": residual,
        "smoke": smoke,
    }
    write_json(EXP21_DIR / "preflight_report.json", report)
    return report


def train(out: Path, resume: bool, target_steps: int, cache_dir_override: Path | None = None) -> None:
    config, roster = bind()
    if target_steps < 1 or target_steps > int(config["t_max"]):
        raise ValueError(f"target_steps must be in [1, {config['t_max']}], got {target_steps}")
    runtime = setup_deterministic_cuda(config["seed"])
    cache_dir, cache_idx = resolve_readonly_train_cache(config, roster, cache_dir_override=cache_dir_override)
    refs = verify_cache(roster["development"])
    cache_summary = {
        "readonly_cache_dir": str(cache_dir),
        "num_songs": cache_idx["num_songs"],
        "num_artists": cache_idx["num_artists"],
        "total_frames": cache_idx["total_frames"],
        "total_bytes": cache_idx["total_bytes"],
    }
    record = provenance(config, refs, runtime, "train", cache_summary=cache_summary)

    if not resume:
        out.mkdir(exist_ok=False, parents=True)

    pilot_steps = int(config["pilot_steps"])
    pilot_every = int(config.get("pilot_validation_every", 1000))
    long_every = int(config.get("long_run_validation_every", 2000))
    milestone_every = int(config.get("milestone_every", 6000))
    honor_early_stop = bool(config.get("honor_early_stop", False))
    bs = int(config["batch_size"])

    store = Exp21CheckpointStore(out, record["identity"], milestone_every=milestone_every)
    with sdpa_kernel(BACKENDS):
        run = Experiment21(config, store.identity, torch.device("cuda"))
        state = open_state(store, record, run, resume)
        if state is not None:
            run.restore(state)
            del state
        log_path = out / "steps.jsonl"
        replay_log(log_path, run.step)

        with Exp21DataLoader(
            cache_dir,
            cache_idx,
            config["seed"],
            config["data_exp21"],
            batch_size=bs,
        ) as data:
            while run.step < target_steps and not (
                honor_early_stop and run.history and run.history[-1]["selection"]["stop"]
            ):
                started = perf_counter()
                with track_compute_failure(out, run.step + 1, "update"):
                    batch, batch_info = data.batch(run.step, device=torch.device("cuda"))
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
                                "pure_inst_count": batch_info["pure_inst_count"],
                                "paired_count": batch_info["paired_count"],
                                "cross_mix_count": batch_info["cross_mix_count"],
                                "vocal_active_count": batch_info["vocal_active_count"],
                                "vocal_active_branch_count": batch_info["vocal_active_branch_count"],
                                "musdb_count": batch_info["musdb_count"],
                                "status_flags": batch_info["status_flags"],
                                "max_linearity_err": batch_info["max_linearity_err"],
                                "max_mixture_peak": batch_info["max_mixture_peak"],
                                "crops": batch_info["crops"],
                                **metrics,
                                **free,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                del batch
                print(
                    f"Update {run.step} loss={metrics['loss']:.5f} lr={metrics['lr']:.2e} "
                    f"{batch_info['status_flags']}",
                    flush=True,
                )
                if should_validate_step(run.step, pilot_steps=pilot_steps, pilot_every=pilot_every, long_every=long_every):
                    with track_compute_failure(out, run.step, "validation"):
                        run.record(run.validate(roster["development"]))
                        if memory_stats()["peak_reserved_gib"] > config["memory_guard_gib"]:
                            raise RuntimeError("CUDA memory guard exceeded during validation")
                    store.commit(run.state())
                    write_live_progress_report(out, config, run.history, target_steps)
                    row = run.history[-1]
                    scores = {name: arm["artist_macro"] for name, arm in row["validation"].items()}
                    print(f"Validation {run.step} {scores} {row['selection']}", flush=True)

        reason = (
            "pilot_boundary"
            if run.step == pilot_steps
            else ("max_updates" if run.step == int(config["t_max"]) else "target_steps_reached")
        )
        selection = run.history[-1]["selection"] if run.history else {}
        status = qualification_status(selection)
        write_json(
            out / "completion.json",
            {"step": run.step, "reason": reason, "selection": selection, "qualification_status": status},
        )
        if run.step >= pilot_steps and any(r["step"] == pilot_steps for r in run.history):
            report = generate_pilot_report(out, config, roster["development"])
            print(f"EXP21 PILOT DECISION: {report['gate_evaluation']['decision']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--authorize-pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--target-steps", "--max-steps", dest="target_steps", type=int, default=None)
    args = parser.parse_args()

    selected_actions = sum(bool(x) for x in (args.smoke_test, args.build_cache, args.preflight, args.authorize_pilot))
    if selected_actions > 1:
        parser.error("Choose at most one of --smoke-test, --build-cache, --preflight, --authorize-pilot")
    if selected_actions == 0 and not args.resume:
        parser.error("Specify one of --smoke-test, --build-cache, --preflight, --authorize-pilot, or --resume")

    cfg, roster = bind()
    if args.smoke_test:
        res = run_smoke_test(cfg, roster, verify_dev_cache=False)
        print(json.dumps(res, indent=2), flush=True)
    elif args.build_cache:
        rep = build_exp21_cache(cfg, output_dir=args.cache_dir, roster_override=roster, verbose=True)
        print(
            json.dumps(
                {
                    "cache_dir": rep["cache_dir"],
                    "total_songs": rep["total_songs"],
                    "total_artists": rep["total_artists"],
                    "total_hours": rep["total_hours"],
                    "by_source": rep["by_source"],
                    "sampling_weight_shares": rep["sampling_weight_shares"],
                    "skipped_count": len(rep["skipped"]),
                },
                indent=2,
            ),
            flush=True,
        )
    elif args.preflight:
        res = run_preflight(cfg, roster, cache_dir_override=args.cache_dir)
        print(json.dumps(res, indent=2), flush=True)
    else:
        out = args.out.resolve()
        if out.parent != (EXP21_DIR / "runs").resolve():
            parser.error("Training outputs must be direct children of exp21_expanded_data/runs")
        if args.target_steps is not None:
            target_steps = int(args.target_steps)
        elif args.resume and not args.authorize_pilot:
            target_steps = int(cfg["t_max"])
        else:
            target_steps = int(cfg["pilot_steps"])
        train(out, args.resume, target_steps, cache_dir_override=args.cache_dir)


if __name__ == "__main__":
    main()
