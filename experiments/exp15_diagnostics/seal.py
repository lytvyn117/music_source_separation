"""Read-only provenance seal, deterministic runtime setup, and allowlisted staging guards for Exp15."""
import sys

sys.dont_write_bytecode = True

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import mkdtemp

import numpy as np
import soundfile as sf
import torch
from torch.nn.attention import SDPBackend

EXP15_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP15_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
RUN_DIR = EXP10_DIR / "runs" / "exp10_seed909"
CONFIG_PATH = EXP15_DIR / "config_exp15.json"

for _path in (str(EXP15_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from checkpoint import file_hash, read_json
from data import RestrictedArchive, load_roster, open_references, verify_cache
from loader import Shard
from scratch_model import Separator, seed_all
from scratch_train import model_digest

BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
GIB = 1024 ** 3
MIB = 1024 ** 2

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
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

_SEAL_SNAPSHOT: dict[str, dict[str, object]] | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    return read_json(cfg_path)


def load_exp10_roster() -> dict:
    return load_roster()


def allowed_uuids(roster: dict | None = None, role: str | None = None) -> set[str]:
    if roster is None:
        roster = load_exp10_roster()
    if role == "train":
        return set(roster["train"].keys())
    if role == "development":
        return set(roster["development"].keys())
    if role is None:
        return set(roster["train"].keys()) | set(roster["development"].keys())
    raise ValueError(f"Unknown roster role: {role!r}")


def assert_allowed_uuid(uuid_str: str, roster: dict | None = None, role: str | None = None) -> str:
    if not isinstance(uuid_str, str) or not _UUID_RE.fullmatch(uuid_str):
        raise ValueError(f"Malformed or non-UUID identifier rejected: {uuid_str!r}")
    allowed = allowed_uuids(roster, role=role)
    if uuid_str not in allowed:
        scope = role if role is not None else "train|development"
        raise ValueError(f"UUID {uuid_str} is outside the allowlisted {scope} roster")
    return uuid_str


def assert_safe_path(path_like: str | Path, roster: dict | None = None, role: str | None = None) -> str:
    raw = str(path_like)
    norm = raw.replace("\\", "/").casefold()
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in norm:
            raise ValueError(f"Forbidden or sealed/ACL-locked path rejected: {raw!r}")
    if _LOCKED_STEP_RE.search(norm):
        raise ValueError(f"ACL-locked numbered checkpoint path rejected: {raw!r}")
    if roster is None:
        roster = load_exp10_roster()
    allowed = allowed_uuids(roster, role=role)
    for match in _UUID_RE.finditer(norm):
        candidate = match.group(0)
        if candidate not in allowed:
            raise ValueError(f"Path references non-allowlisted UUID {candidate}: {raw!r}")
    return raw


def _explicit_allowlist(run_meta: dict, development: dict) -> list[tuple[str, Path, str | None]]:
    """Return explicit (label, absolute_path, expected_sha256_or_None) tuples without directory walking."""
    items: list[tuple[str, Path, str | None]] = []
    for rel, expected_sha in sorted(run_meta["files_sha256"].items()):
        target = EXP10_DIR / rel
        assert_safe_path(target, role=None)
        items.append((f"exp10_scratch/{rel}", target, expected_sha))

    for fname in ("run.json", "checkpoint_index.json", "validation_history.json", "best_overall.pt"):
        target = RUN_DIR / fname
        assert_safe_path(target, role=None)
        items.append((f"exp10_scratch/runs/exp10_seed909/{fname}", target, None))

    cache_index_path = EXP10_DIR / "development_cache" / "index.json"
    items.append(("exp10_scratch/development_cache/index.json", cache_index_path, None))
    for uuid_str in sorted(development.keys()):
        expected_sha = run_meta["development_cache"][uuid_str]["sha256"]
        npy_path = EXP10_DIR / "development_cache" / f"{uuid_str}.npy"
        assert_safe_path(npy_path, role="development")
        items.append((f"exp10_scratch/development_cache/{uuid_str}.npy", npy_path, expected_sha))
    return items


def seal_verify(cfg: dict | None = None) -> dict:
    """Verify SHA-256 of explicit exp10_scratch allowlist and development_cache; store snapshot."""
    global _SEAL_SNAPSHOT
    if cfg is None:
        cfg = load_config()
    roster = load_exp10_roster()
    if roster.get("holdout") != "external and sealed":
        raise ValueError("Unexpected holdout status in exp10_scratch/roster.json")

    run_meta = read_json(RUN_DIR / "run.json")
    if run_meta.get("identity") != cfg["expected_run_identity"]:
        raise ValueError(
            f"Run identity mismatch: {run_meta.get('identity')} != {cfg['expected_run_identity']}"
        )

    ckpt_index = read_json(RUN_DIR / "checkpoint_index.json")
    best_meta = ckpt_index.get("best_overall") or {}
    if best_meta.get("sha256") != cfg["expected_checkpoint_sha256"]:
        raise ValueError("checkpoint_index.json best_overall SHA-256 mismatch")
    if best_meta.get("step") != cfg["checkpoint_step"]:
        raise ValueError(f"Unexpected best_overall step: {best_meta.get('step')}")

    exp10_config = read_json(EXP10_DIR / "config.json")
    if exp10_config.get("initial_model_sha256") != cfg["expected_initial_model_sha256"]:
        raise ValueError("exp10_scratch/config.json initial_model_sha256 mismatch")

    dev_cache_index = verify_cache(roster["development"])
    if dev_cache_index != run_meta["development_cache"]:
        raise ValueError("development_cache index differs from run.json")

    snapshot: dict[str, dict[str, object]] = {}
    for label, path, expected_sha in _explicit_allowlist(run_meta, roster["development"]):
        if not path.is_file():
            raise FileNotFoundError(f"Allowlisted baseline file missing: {path}")
        actual_sha = file_hash(path)
        actual_bytes = path.stat().st_size
        if expected_sha is not None and actual_sha != expected_sha:
            raise ValueError(f"Allowlisted SHA-256 mismatch for {label}: {actual_sha} != {expected_sha}")
        if label.endswith("/best_overall.pt") and actual_sha != cfg["expected_checkpoint_sha256"]:
            raise ValueError(
                f"best_overall.pt SHA-256 mismatch: {actual_sha} != {cfg['expected_checkpoint_sha256']}"
            )
        snapshot[label] = {
            "path": str(path),
            "sha256": actual_sha,
            "bytes": int(actual_bytes),
        }

    _SEAL_SNAPSHOT = snapshot
    return {
        "verified_at_utc": utc_now(),
        "run_identity": run_meta["identity"],
        "checkpoint_sha256": snapshot["exp10_scratch/runs/exp10_seed909/best_overall.pt"]["sha256"],
        "config_sha256": snapshot["exp10_scratch/config.json"]["sha256"],
        "roster_sha256": snapshot["exp10_scratch/roster.json"]["sha256"],
        "allowlist_file_count": len(snapshot),
        "allowlist_files_sha256": {k: v["sha256"] for k, v in snapshot.items()},
        "development_cache_count": len(dev_cache_index),
        "train_uuid_count": len(roster["train"]),
    }


def verify_untouched(snapshot: dict[str, dict[str, object]] | None = None) -> dict:
    """Assert identical SHA-256 and byte sizes across every file in the explicit allowlist."""
    ref = snapshot if snapshot is not None else _SEAL_SNAPSHOT
    if not ref:
        raise RuntimeError("seal_verify() must be called before verify_untouched()")
    mismatches = []
    for label, info in ref.items():
        path = Path(str(info["path"]))
        if not path.is_file():
            mismatches.append(f"Missing file: {label}")
            continue
        actual_sha = file_hash(path)
        actual_bytes = path.stat().st_size
        if actual_sha != info["sha256"] or actual_bytes != info["bytes"]:
            mismatches.append(
                f"Modified file {label}: sha={actual_sha} bytes={actual_bytes} "
                f"(expected sha={info['sha256']} bytes={info['bytes']})"
            )
    if mismatches:
        raise RuntimeError("Baseline integrity violation: " + "; ".join(mismatches))
    return {
        "verified_at_utc": utc_now(),
        "untouched_file_count": len(ref),
        "all_match": True,
    }


def configure_deterministic_runtime(seed: int = 909) -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    seed_all(seed, deterministic=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Exp15 diagnostics")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 is required for Exp15 diagnostics")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free_vram, total_vram = torch.cuda.mem_get_info()
    disk_usage = shutil.disk_usage(EXP15_DIR)
    driver_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "driver": sorted({line.strip() for line in driver_lines if line.strip()}),
        "device_index": torch.cuda.current_device(),
        "numpy": np.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "threads": torch.get_num_threads(),
        "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "attention_backends": [b.name for b in BACKENDS],
        "free_vram_gib": free_vram / GIB,
        "total_vram_gib": total_vram / GIB,
        "free_disk_gib": disk_usage.free / GIB,
    }


def state_dict_digest(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key, tensor in state_dict.items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_frozen_checkpoint(cfg: dict | None = None) -> tuple[dict, dict[str, str]]:
    if cfg is None:
        cfg = load_config()
    ckpt_path = RUN_DIR / "best_overall.pt"
    assert_safe_path(ckpt_path)
    actual_sha = file_hash(ckpt_path)
    if actual_sha != cfg["expected_checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {actual_sha}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if state.get("identity") != cfg["expected_run_identity"]:
        raise ValueError("Checkpoint identity mismatch")
    if state.get("step") != cfg["checkpoint_step"]:
        raise ValueError(f"Checkpoint step mismatch: {state.get('step')}")
    if state["ema"].get("updates") != cfg["checkpoint_step"]:
        raise ValueError("Checkpoint EMA update count mismatch")

    raw_state = state["raw_model"]
    ema_state = state["ema"]["weights"]

    probe = Separator(checkpoint_blocks=False)
    probe.load_state_dict(raw_state, strict=True)
    raw_digest = model_digest(probe)
    if raw_digest != cfg["expected_raw_tensor_sha256"]:
        raise ValueError(f"Raw tensor digest mismatch: {raw_digest} != {cfg['expected_raw_tensor_sha256']}")

    probe.load_state_dict(ema_state, strict=True)
    ema_digest = model_digest(probe)
    if ema_digest == raw_digest:
        raise ValueError("EMA and Raw weights are unexpectedly identical")

    for name, weights in (("raw", raw_state), ("ema", ema_state)):
        for k, tensor in weights.items():
            if tensor.dtype != torch.float32 or not bool(tensor.isfinite().all()):
                raise ValueError(f"Nonfinite or non-FP32 tensor in {name}: {k}")

    return state, {"checkpoint_sha256": actual_sha, "raw_tensor_sha256": raw_digest, "ema_tensor_sha256": ema_digest}


def build_fresh_step0_model(seed: int = 909, expected_sha256: str | None = None) -> Separator:
    """Create a freshly initialized CPU Separator from seed 909 while preserving caller RNG state."""
    py_rng = os.urandom(0)  # placeholder to keep lint happy; capture actual RNG below
    del py_rng
    import random

    saved_py = random.getstate()
    saved_np = np.random.get_state()
    saved_cpu = torch.get_rng_state()
    saved_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        seed_all(seed, deterministic=True)
        model = Separator(checkpoint_blocks=False)
        digest = model_digest(model)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"Step-0 model digest mismatch: {digest} != {expected_sha256}")
        return model
    finally:
        random.setstate(saved_py)
        np.random.set_state(saved_np)
        torch.set_rng_state(saved_cpu)
        if saved_cuda is not None:
            torch.cuda.set_rng_state_all(saved_cuda)


def resolve_moisesdb_archive(cfg: dict | None = None, roster: dict | None = None) -> Path:
    if cfg is None:
        cfg = load_config()
    if roster is None:
        roster = load_exp10_roster()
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
    raise FileNotFoundError(f"Could not find MoisesDB archive in candidates: {[str(c) for c in candidates]}")


@contextmanager
def stage_single_train_song(
    archive_path: Path,
    roster: dict,
    uuid_str: str,
    temp_root: Path | None = None,
):
    """Stage exactly one allowlisted training song into an auto-cleaned temporary directory."""
    assert_allowed_uuid(uuid_str, roster=roster, role="train")
    song = roster["train"][uuid_str]
    expected_frames = int(roster["shard_plan"]["frames_by_uuid"][uuid_str])
    budget_bytes = int(roster["shard_plan"]["budget_bytes"])

    parent_dir = Path(temp_root) if temp_root is not None else EXP15_DIR
    parent_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(mkdtemp(prefix="exp15_stage_", dir=parent_dir))
    try:
        with RestrictedArchive(archive_path, {uuid_str: song}) as arc, Shard(temp_dir, budget_bytes) as shard:
            staged = shard.stage(arc, song)
            if int(staged["frames"]) != expected_frames:
                raise ValueError(
                    f"Staged frames mismatch for {uuid_str}: {staged['frames']} != {expected_frames}"
                )
            yield shard, staged, temp_dir
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        if temp_dir.exists():
            raise RuntimeError(f"Failed to remove temporary staging directory: {temp_dir}")
