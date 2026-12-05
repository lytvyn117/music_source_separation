"""Isolated Exp20 pilot (RMS equivariance, cap-4.0 mask, and 10% pure-instrumental silence samples) on top of Exp19."""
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

EXP20_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP20_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
EXP12_DIR = REPO_ROOT / "exp12_stereo_loss"
EXP19_DIR = REPO_ROOT / "exp19_data_aug"

for _p in (str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import (
    BEST_ALIASES,
    EMA,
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
from data import load_roster, open_references, verify_cache
from data_exp20 import (
    Exp20DataLoader,
    open_readonly_train_cache,
    prepare_train_cache,
    resolve_archive,
    rmtree_force,
)
from loss_candidates import WEIGHTS as LOSS_CANDIDATE_WEIGHTS, get_loss
from metrics import compute_framewise_metrics
from model_exp20 import MASK_CAP, MASK_DENOM_SQ, RMS_ANCHOR, RMS_FLOOR, SeparatorExp20
from scratch_model import SEGMENT, seed_all
from scratch_train import ExactRun, model_digest
from selection import decision
from validation import METRICS as EXP10_METRICS, energy, side_sdr

BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
CONFIG_PATH = EXP20_DIR / "config_exp20.json"
DEFAULT_RUN_DIR = EXP20_DIR / "runs" / "exp20_seed909"
EXP10_RUN_DIR = EXP10_DIR / "runs" / "exp10_seed909"
EXP19_HISTORY_PATH = EXP19_DIR / "runs" / "exp19_seed909" / "validation_history.json"
EXP12_HISTORY_PATH = EXP12_DIR / "runs" / "exp12_pilot_seed909" / "validation_history.json"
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
    if cfg.get("t_max") != 24000 or cfg["scheduler"]["T_max"] != 24000:
        raise ValueError("Expected T_max=24000")
    if cfg.get("loss_objective") != "normalized_mse_bleed":
        raise ValueError(f"Expected normalized_mse_bleed, got {cfg.get('loss_objective')!r}")
    if cfg.get("loss_weights") != EXP10_LOSS_WEIGHTS:
        raise ValueError("config_exp20.json loss_weights mismatch with Exp10 normalized_mse_bleed")
    m_cfg = cfg.get("model_exp20", {})
    if (
        float(m_cfg.get("rms_anchor", -1)) != RMS_ANCHOR
        or float(m_cfg.get("rms_floor", -1)) != RMS_FLOOR
        or float(m_cfg.get("mask_cap", -1)) != MASK_CAP
        or float(m_cfg.get("mask_denom_sq", -1)) != MASK_DENOM_SQ
    ):
        raise ValueError("config_exp20.json model_exp20 constants mismatch with model_exp20.py")
    return cfg


def bind(cfg: dict | None = None) -> tuple[dict, dict]:
    config = load_config() if cfg is None else cfg
    roster = load_roster()
    exp10_cfg = read_json(EXP10_DIR / "config.json")
    exp10_settings = exp10_cfg["exp09_settings"]
    if exp10_cfg["initial_model_sha256"] != config["expected_initial_model_sha256"]:
        raise ValueError("Exp10 initial_model_sha256 differs from config_exp20.json")
    if exp10_settings["loss"] != config["loss_weights"]:
        raise ValueError("Exp10 loss weights differ from config_exp20.json")
    if exp10_settings["microbatch"] != config["batch_size"]:
        raise ValueError("Batch size differs from Exp10")
    if exp10_settings["accumulation"] != config["accumulation"]:
        raise ValueError("Accumulation differs from Exp10")
    if exp10_settings["updates"] != config["t_max"]:
        raise ValueError("T_max differs from Exp10 updates")
    if exp10_settings["optimizer"] != config["optimizer"]:
        raise ValueError("Optimizer settings differ from Exp10")
    if exp10_cfg["scheduler"] != config["scheduler"]:
        raise ValueError("Scheduler settings differ from Exp10")
    if exp10_cfg["ema_decay"] != config["ema_decay"]:
        raise ValueError("EMA decay differs from Exp10")
    if exp10_cfg["roster_sha256"] != config["expected_roster_sha256"]:
        raise ValueError("Exp10 roster_sha256 differs from config_exp20.json")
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
        EXP20_DIR / "model_exp20.py",
        EXP20_DIR / "data_exp20.py",
        EXP20_DIR / "train_exp20.py",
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
        "model": "SeparatorExp20 (zero-parameter RMS-equivariant cap-4.0 wrapper on Exp10 Separator)",
        "model_exp20": config["model_exp20"],
        "loss_objective": config["loss_objective"],
        "loss_weights": config["loss_weights"],
        "t_max": config["t_max"],
        "scheduler": config["scheduler"],
        "ema_decay": config["ema_decay"],
        "data_exp20": config["data_exp20"],
        "validation_weights": ["raw", "ema"],
        "stopping_weights": "ema",
        "initial_model_sha256": config["expected_initial_model_sha256"],
        "files_sha256": files_sha,
        "development_cache": references,
        "train_cache": cache_summary,
        "runtime": runtime,
    }
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {"identity": identity, **payload}


def ema_digest(ema: EMA) -> str:
    h = hashlib.sha256()
    for key in sorted(ema.weights):
        h.update(key.encode())
        h.update(ema.weights[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def song_metrics_exp20(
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


def artist_macro_exp20(rows: list[dict], metrics: tuple[str, ...] = EXTENDED_METRICS) -> dict[str, float]:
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
def evaluate_exp20(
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
                **song_metrics_exp20(mix, vocals, instrumental, pred_v, mix - pred_v),
            }
        )
    return {"songs": rows, "artist_macro": artist_macro_exp20(rows)}


class Experiment20:
    """Exp20 training runner (SeparatorExp20 + untouched normalized_mse_bleed, AdamW, CosineAnnealingLR, EMA 0.999)."""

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
                        **evaluate_exp20(eval_model, development, self.device, ids, reference_loader=reference_loader),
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


def open_state(store: Store, record: dict, run: Experiment20, resume: bool):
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


def compare_against_baseline(exp20_val: dict, baseline_val: dict, development: dict, baseline_label: str) -> dict:
    shared_metrics = tuple(m for m, _ in COMPARISON_METRICS)
    arms_out = {}
    for arm_name in ("raw", "ema"):
        new_songs, new_artists, new_macro = _artist_means_for_arm(exp20_val[arm_name], development, shared_metrics)
        old_songs, old_artists, old_macro = _artist_means_for_arm(baseline_val[arm_name], development, shared_metrics)
        stats = {}
        for metric_key, higher in COMPARISON_METRICS:
            deltas_by_artist = {
                a: new_artists[a][metric_key] - old_artists[a][metric_key]
                for a in sorted(new_artists)
            }
            stats[metric_key] = {
                "exp20": new_macro[metric_key],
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
            "exp20_max_mixture_residual": worst_new_res,
            f"{baseline_label}_max_mixture_residual": worst_old_res,
        }
    return arms_out


def summarize_exp19_comparison(
    exp20_val: dict,
    exp19_val: dict,
    development: dict,
    exp10_val: dict | None = None,
) -> dict:
    """Compare Exp20 vs Exp19 on 7-artist macro and sparse-vocal silence-bleed recovery (sunnysideup & 8a6c9c1f)."""
    macro_comp = compare_against_baseline(exp20_val, exp19_val, development, "exp19")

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
        s20 = {r["uuid"]: r for r in exp20_val[arm_name]["songs"]}
        s19 = {r["uuid"]: r for r in exp19_val[arm_name]["songs"]}
        s10 = {r["uuid"]: r for r in exp10_val[arm_name]["songs"]} if exp10_val is not None else None

        arm_rec: dict[str, dict] = {}
        if sunnysideup_uuids:
            artist_summary = {}
            for key in recovery_metrics:
                vals20 = [s20[u].get(key) for u in sunnysideup_uuids]
                vals19 = [s19[u].get(key) for u in sunnysideup_uuids]
                if all(v is not None and math.isfinite(v) for v in vals20) and all(
                    v is not None and math.isfinite(v) for v in vals19
                ):
                    m20 = float(np.mean(vals20))
                    m19 = float(np.mean(vals19))
                    entry = {"exp20": m20, "exp19": m19, "delta_vs_exp19": m20 - m19}
                    if s10 is not None:
                        vals10 = [s10[u].get(key) for u in sunnysideup_uuids]
                        if all(v is not None and math.isfinite(v) for v in vals10):
                            m10 = float(np.mean(vals10))
                            entry["exp10"] = m10
                            entry["delta_vs_exp10"] = m20 - m10
                    artist_summary[key] = entry
            arm_rec["sunnysideup_artist"] = {
                "song_count": len(sunnysideup_uuids),
                "metrics": artist_summary,
            }

        if sparse_uuid is not None:
            song_summary = {}
            for key in recovery_metrics:
                v20 = s20[sparse_uuid].get(key)
                v19 = s19[sparse_uuid].get(key)
                if v20 is not None and v19 is not None and math.isfinite(v20) and math.isfinite(v19):
                    entry = {"exp20": float(v20), "exp19": float(v19), "delta_vs_exp19": float(v20 - v19)}
                    if s10 is not None:
                        v10 = s10[sparse_uuid].get(key)
                        if v10 is not None and math.isfinite(v10):
                            entry["exp10"] = float(v10)
                            entry["delta_vs_exp10"] = float(v20 - v10)
                    song_summary[key] = entry
            arm_rec["sparse_song_8a6c9c1f"] = {
                "uuid": sparse_uuid,
                "metrics": song_summary,
            }

        recovery[arm_name] = arm_rec

    return {
        "macro_vs_exp19": macro_comp,
        "silence_bleed_recovery": recovery,
    }


def evaluate_pilot_gates(
    exp20_val: dict,
    exp10_val: dict,
    development: dict,
    gates_cfg: dict,
    clean_compute_history: bool = True,
) -> dict:
    comp = compare_against_baseline(exp20_val, exp10_val, development, "exp10")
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
        "# EXP20 RMS-Equivariant + Cap-4.0 + Silence-Safe Step-6,000 Pilot Report",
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
            "| Metric | Exp20 | Exp10 | Delta | HL Delta | Exact p (2-sided) | LOAO [min, max] | Artists Improved |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, _ in COMPARISON_METRICS:
            row = m[key]
            loao = f"[{row['loao_min']:+.4f}, {row['loao_max']:+.4f}]"
            lines.append(
                f"| {key} | {row['exp20']:.4f} | {row['exp10']:.4f} | {row['delta']:+.4f} | "
                f"{row['hodges_lehmann_delta']:+.4f} | {row['exact_p_two_sided']:.6f} | {loao} | "
                f"{row['artists_improved']}/7 |"
            )
        lines.append("")
    lines += [
        "## Extended Step-6,000 Metrics (Exp20 Only)",
        "",
        "| Arm | Vocal SI-SDR (dB) | Inst SI-SDR (dB) | Signed Vocal Bleed | Inst-to-Vocal Bleed |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ("raw", "ema"):
        macro = report["exp20_step_6000"][arm]["artist_macro"]
        lines.append(
            f"| {arm.upper()} | {macro['vocal_si_sdr_db']:.4f} | {macro['instrumental_si_sdr_db']:.4f} | "
            f"{macro['signed_vocal_bleed_coeff']:+.5f} | {macro['inst_to_vocal_bleed_coeff']:+.5f} |"
        )
    lines.append("")

    if report.get("comparison_vs_exp19") is not None:
        comp19 = report["comparison_vs_exp19"]
        lines += ["## Step-6,000 vs Exp19 (Macro & Sparse-Vocal Silence-Bleed Recovery)", ""]
        for arm in ("raw", "ema"):
            m19 = comp19["macro_vs_exp19"][arm]["metrics"]
            lines += [
                f"### {arm.upper()} Macro vs Exp19",
                "",
                "| Metric | Exp20 | Exp19 | Delta | Exact p (2-sided) | Artists Improved |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for key, _ in COMPARISON_METRICS:
                row = m19[key]
                lines.append(
                    f"| {key} | {row['exp20']:.4f} | {row['exp19']:.4f} | {row['delta']:+.4f} | "
                    f"{row['exact_p_two_sided']:.6f} | {row['artists_improved']}/7 |"
                )
            lines.append("")

        lines += ["### Sparse-Vocal Silence-Bleed Recovery (`sunnysideup` & `8a6c9c1f`)", ""]
        rec = comp19["silence_bleed_recovery"]
        for arm in ("raw", "ema"):
            arm_rec = rec.get(arm, {})
            if "sunnysideup_artist" in arm_rec:
                am = arm_rec["sunnysideup_artist"]["metrics"]
                inst_a = am.get("instrumental_sdr_db")
                voc_a = am.get("vocal_sdr_db")
                if inst_a and voc_a:
                    lines.append(
                        f"- **{arm.upper()} `sunnysideup` ({arm_rec['sunnysideup_artist']['song_count']} songs)**: "
                        f"Inst SDR {inst_a['exp20']:.4f} dB (vs Exp19 {inst_a['exp19']:.4f}, delta {inst_a['delta_vs_exp19']:+.4f} dB), "
                        f"Vocal SDR {voc_a['exp20']:.4f} dB (vs Exp19 {voc_a['exp19']:.4f}, delta {voc_a['delta_vs_exp19']:+.4f} dB)"
                    )
            if "sparse_song_8a6c9c1f" in arm_rec:
                sm = arm_rec["sparse_song_8a6c9c1f"]["metrics"]
                inst_s = sm.get("instrumental_sdr_db")
                voc_s = sm.get("vocal_sdr_db")
                if inst_s and voc_s:
                    exp10_note = f", vs Exp10 {inst_s['delta_vs_exp10']:+.4f} dB" if "delta_vs_exp10" in inst_s else ""
                    lines.append(
                        f"- **{arm.upper()} `{arm_rec['sparse_song_8a6c9c1f']['uuid']}`**: "
                        f"Inst SDR {inst_s['exp20']:.4f} dB (vs Exp19 {inst_s['exp19']:.4f}, delta {inst_s['delta_vs_exp19']:+.4f} dB{exp10_note}), "
                        f"Vocal SDR {voc_s['exp20']:.4f} dB (vs Exp19 {voc_s['exp19']:.4f}, delta {voc_s['delta_vs_exp19']:+.4f} dB)"
                    )
        lines.append("")

    if report.get("comparison_vs_exp12") is not None:
        lines += ["## Step-6,000 vs Exp12", ""]
        for arm in ("raw", "ema"):
            m12 = report["comparison_vs_exp12"][arm]["metrics"]
            lines.append(
                f"- **{arm.upper()}**: Vocal SDR {m12['vocal_sdr_db']['delta']:+.4f} dB, "
                f"Inst SDR {m12['instrumental_sdr_db']['delta']:+.4f} dB, "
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

    comp_exp19 = None
    if EXP19_HISTORY_PATH.is_file() and file_hash(EXP19_HISTORY_PATH) == config["expected_exp19_validation_history_sha256"]:
        exp19_6k = next((r["validation"] for r in read_json(EXP19_HISTORY_PATH) if r["step"] == config["pilot_steps"]), None)
        if exp19_6k is not None:
            comp_exp19 = summarize_exp19_comparison(step6k["validation"], exp19_6k, development, exp10_val=exp10_6k)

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
        "exp20_step_6000": step6k["validation"],
        "gate_evaluation": gate_eval,
        "comparison_vs_exp19": comp_exp19,
        "comparison_vs_exp12": comp_exp12,
    }
    md_text = _render_pilot_markdown(report)
    write_json(run_dir / "EXP20_PILOT_RESULTS.json", report)
    (run_dir / "EXP20_PILOT_REPORT.md").write_text(md_text, encoding="utf-8")
    if run_dir.resolve() == DEFAULT_RUN_DIR.resolve():
        write_json(EXP20_DIR / "EXP20_PILOT_RESULTS.json", report)
        (EXP20_DIR / "EXP20_PILOT_REPORT.md").write_text(md_text, encoding="utf-8")
    return report


def _select_smoke_subset(roster: dict) -> tuple[dict, dict[str, int]]:
    """Select 4 short training songs spanning 3 distinct artists for fast GPU smoke testing."""
    train = roster["train"]
    frames_by_uuid = roster["shard_plan"]["frames_by_uuid"]
    by_artist: dict[str, list[str]] = defaultdict(list)
    for uuid, row in train.items():
        by_artist[row["artist_key"]].append(uuid)
    for artist in by_artist:
        by_artist[artist].sort(key=lambda u: (frames_by_uuid[u], u))

    multi_artists = [a for a, uuids in by_artist.items() if len(uuids) >= 2]
    multi_artists.sort(key=lambda a: (frames_by_uuid[by_artist[a][0]] + frames_by_uuid[by_artist[a][1]], a))
    anchor_artist = multi_artists[0]
    selected = list(by_artist[anchor_artist][:2])

    other_candidates = [by_artist[a][0] for a in sorted(by_artist) if a != anchor_artist]
    other_candidates.sort(key=lambda u: (frames_by_uuid[u], u))
    selected.extend(other_candidates[:2])

    subset = {u: train[u] for u in selected}
    subset_frames = {u: int(frames_by_uuid[u]) for u in selected}
    return subset, subset_frames


def run_smoke_test(cfg: dict, roster: dict, verify_dev_cache: bool = False) -> dict:
    runtime = setup_deterministic_cuda(cfg["seed"])
    subset_songs, subset_frames = _select_smoke_subset(roster)
    archive = resolve_archive(cfg, subset_songs)
    dev_refs = verify_cache(roster["development"]) if verify_dev_cache else {"skipped_in_smoke": True}

    temp_root = Path(mkdtemp(prefix="exp20_smoke_"))
    try:
        cache_dir = temp_root / "cache_4"
        cache_idx = prepare_train_cache(
            archive,
            cache_dir,
            subset_songs,
            subset_frames,
            cfg["data_exp20"],
            verbose=False,
        )
        cache_summary = {
            "num_songs": cache_idx["num_songs"],
            "num_artists": cache_idx["num_artists"],
            "total_frames": cache_idx["total_frames"],
            "total_bytes": cache_idx["total_bytes"],
        }
        record = provenance(cfg, dev_refs, runtime, "smoke", cache_summary=cache_summary)
        device = torch.device("cuda")

        with Exp20DataLoader(
            cache_dir,
            cache_idx,
            cfg["seed"],
            cfg["data_exp20"],
            batch_size=int(cfg["batch_size"]),
        ) as loader:
            probe_pure_inst = 0
            probe_paired = 0
            probe_cross = 0
            probe_active_branch = 0
            probe_active = 0
            max_lin_err = 0.0
            max_peak = 0.0
            for probe_step in range(16):
                _, summary = loader.batch(probe_step, device=None)
                probe_pure_inst += summary["pure_inst_count"]
                probe_paired += summary["paired_count"]
                probe_cross += summary["cross_mix_count"]
                probe_active_branch += summary["vocal_active_branch_count"]
                probe_active += summary["vocal_active_count"]
                max_lin_err = max(max_lin_err, summary["max_linearity_err"])
                max_peak = max(max_peak, summary["max_mixture_peak"])
            if probe_pure_inst == 0 or probe_paired == 0 or probe_cross == 0:
                raise RuntimeError(
                    f"Expected pure_inst, paired, and cross_mix in smoke probe (64 draws), "
                    f"got pure_inst={probe_pure_inst}, paired={probe_paired}, cross={probe_cross}"
                )
            if max_lin_err >= 1e-5 or max_peak > float(cfg["data_exp20"]["peak_limit"]) + 1e-6:
                raise RuntimeError(f"Augmentation invariant violated in smoke: err={max_lin_err}, peak={max_peak}")

            torch.cuda.reset_peak_memory_stats()
            step_times = []
            losses = []
            lrs = []
            grad_norms = []
            pure_inst_counts = []
            cross_counts = []
            active_counts = []

            ckpt_dir = temp_root / "ckpt_test"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            with Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store, sdpa_kernel(BACKENDS):
                run = Experiment20(cfg, store.identity, device)
                init_sha = run.initial_model_sha256
                write_json(ckpt_dir / "run.json", record)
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
                    pure_inst_counts.append(b_info["pure_inst_count"])
                    cross_counts.append(b_info["cross_mix_count"])
                    active_counts.append(b_info["vocal_active_count"])
                    print(
                        f"Smoke step {run.step} loss={m['loss']:.5f} lr={m['lr']:.2e} "
                        f"{b_info['status_flags']}",
                        flush=True,
                    )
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
        with (
            Exp20DataLoader(
                cache_dir,
                cache_idx,
                cfg["seed"],
                cfg["data_exp20"],
                batch_size=int(cfg["batch_size"]),
            ) as resumed_loader,
            Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store,
            sdpa_kernel(BACKENDS),
        ):
            resumed = Experiment20(cfg, store.identity, device)
            resumed.restore(store.recover())
            while resumed.step < 4:
                batch, _ = resumed_loader.batch(resumed.step, device=device)
                resumed.update(batch)
            resumed_digest = model_digest(resumed.raw.model)
            resumed_ema_digest = ema_digest(resumed.ema)
            if resumed_digest != uninterrupted_digest:
                raise RuntimeError(f"Resume raw parity mismatch: {resumed_digest} != {uninterrupted_digest}")
            if resumed_ema_digest != uninterrupted_ema_digest:
                raise RuntimeError(f"Resume EMA parity mismatch: {resumed_ema_digest} != {uninterrupted_ema_digest}")

        mean_step_s = float(np.mean(step_times[1:]))
        est_train_hours = (mean_step_s * cfg["pilot_steps"]) / 3600.0
        return {
            "initial_model_sha256": init_sha,
            "model_parameters": sum(p.numel() for p in run.raw.model.parameters()),
            "smoke_songs": sorted(subset_songs),
            "smoke_artists": sorted({v["artist_key"] for v in subset_songs.values()}),
            "probe_64_draws": {
                "pure_inst_count": probe_pure_inst,
                "paired_count": probe_paired,
                "cross_mix_count": probe_cross,
                "vocal_active_branch_count": probe_active_branch,
                "vocal_active_count": probe_active,
                "max_linearity_err": max_lin_err,
                "max_mixture_peak": max_peak,
            },
            "step_times_s": step_times,
            "mean_warm_step_s": mean_step_s,
            "losses": losses,
            "grad_norms": grad_norms,
            "lrs": lrs,
            "pure_inst_counts": pure_inst_counts,
            "cross_mix_counts": cross_counts,
            "vocal_active_counts": active_counts,
            "peak_allocated_gib": mem["peak_allocated_gib"],
            "peak_reserved_gib": mem["peak_reserved_gib"],
            "resume_parity_sha256": resumed_digest,
            "resume_ema_parity_sha256": resumed_ema_digest,
            "estimated_6k_train_hours": est_train_hours,
        }
    finally:
        rmtree_force(temp_root)


def resolve_readonly_train_cache(cfg: dict, roster: dict) -> tuple[Path, dict]:
    cache_dir = (REPO_ROOT / cfg["data_exp20"]["readonly_cache_relpath"]).resolve()
    idx = open_readonly_train_cache(
        cache_dir,
        roster["train"],
        roster["shard_plan"]["frames_by_uuid"],
        cfg["data_exp20"],
    )
    return cache_dir, idx


def run_preflight(cfg: dict, roster: dict) -> dict:
    cache_dir, cache_idx = resolve_readonly_train_cache(cfg, roster)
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
        "train_cache_bytes": cache_idx["total_bytes"],
        "development_cache_count": len(dev_refs),
        "song0_uuid": first_dev_uuid,
        "song0_mixture_residual": residual,
        "smoke": smoke,
    }
    write_json(EXP20_DIR / "preflight_report.json", report)
    return report


def train(out: Path, resume: bool, max_steps: int) -> None:
    config, roster = bind()
    runtime = setup_deterministic_cuda(config["seed"])
    cache_dir, cache_idx = resolve_readonly_train_cache(config, roster)
    refs = verify_cache(roster["development"])
    cache_summary = {
        "readonly_cache_dir": str(cache_dir),
        "num_songs": cache_idx["num_songs"],
        "num_artists": cache_idx["num_artists"],
        "total_frames": cache_idx["total_frames"],
        "total_bytes": cache_idx["total_bytes"],
    }
    record = provenance(config, refs, runtime, "pilot", cache_summary=cache_summary)

    if not resume:
        out.mkdir(exist_ok=False, parents=True)
    interval = int(config["checkpoint_every"])
    bs = int(config["batch_size"])
    with Store(out, record["identity"], interval, int(config["t_max"])) as store, sdpa_kernel(BACKENDS):
        run = Experiment20(config, store.identity, torch.device("cuda"))
        state = open_state(store, record, run, resume)
        if state is not None:
            run.restore(state)
            del state
        log_path = out / "steps.jsonl"
        replay_log(log_path, run.step)

        with Exp20DataLoader(
            cache_dir,
            cache_idx,
            config["seed"],
            config["data_exp20"],
            batch_size=bs,
        ) as data:
            while run.step < max_steps and not (run.history and run.history[-1]["selection"]["stop"]):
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
                    f"pure_inst={batch_info['pure_inst_count']}/{bs} "
                    f"cross={batch_info['cross_mix_count']}/{bs} "
                    f"active={batch_info['vocal_active_count']}/{bs}",
                    flush=True,
                )
                if run.step % interval == 0:
                    with track_compute_failure(out, run.step, "validation"):
                        run.record(run.validate(roster["development"]))
                        if memory_stats()["peak_reserved_gib"] > config["memory_guard_gib"]:
                            raise RuntimeError("CUDA memory guard exceeded during validation")
                    store.commit(run.state())
                    row = run.history[-1]
                    scores = {name: arm["artist_macro"] for name, arm in row["validation"].items()}
                    print(f"Validation {run.step} {scores} {row['selection']}", flush=True)

        reason = (
            "pilot_boundary"
            if run.step == config["pilot_steps"]
            else ("max_updates" if run.step == config["t_max"] else "early_stop")
        )
        selection = run.history[-1]["selection"] if run.history else {}
        status = qualification_status(selection)
        write_json(
            out / "completion.json",
            {"step": run.step, "reason": reason, "selection": selection, "qualification_status": status},
        )
        if run.step >= config["pilot_steps"] and any(r["step"] == config["pilot_steps"] for r in run.history):
            report = generate_pilot_report(out, config, roster["development"])
            print(f"EXP20 PILOT DECISION: {report['gate_evaluation']['decision']}", flush=True)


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
        if out.parent != (EXP20_DIR / "runs").resolve():
            parser.error("Pilot outputs must be direct children of exp20_rms_cap4_silence/runs")
        max_steps = cfg["pilot_steps"] if args.max_steps is None else args.max_steps
        train(out, args.resume, max_steps)


if __name__ == "__main__":
    main()
