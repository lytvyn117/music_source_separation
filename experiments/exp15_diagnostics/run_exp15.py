"""Read-only Exp15 forensic diagnostic, zero-training TTA benchmark, and gradient calibration runner."""
import sys

sys.dont_write_bytecode = True

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

EXP15_DIR = Path(__file__).resolve().parent
EXP10_DIR = EXP15_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
for _p in (str(EXP15_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import read_json
from chunking import OverlapAdd, chunk_batch, chunk_starts
from data import open_references
from loss_probes import ALL_PROBE_TERM_NAMES, measure_batch_gradients
from metrics_ext import (
    BAND_GROUPS,
    PJ_BIN_LABELS,
    active_inactive_side_metrics,
    band62_and_stereo_profile,
    boundary_and_scale_audit,
    cirm_saturation_audit,
    exact_artist_permutation_test,
    extended_song_diagnostics,
    extract_prediction_and_mask,
    safe_artist_macro,
)
from scratch_model import RATE, SEGMENT, Separator
from seal import (
    BACKENDS,
    EXP15_DIR as SEAL_EXP15_DIR,
    GIB,
    MIB,
    RUN_DIR,
    assert_allowed_uuid,
    build_fresh_step0_model,
    configure_deterministic_runtime,
    load_config,
    load_exp10_roster,
    load_frozen_checkpoint,
    resolve_moisesdb_archive,
    seal_verify,
    stage_single_train_song,
    utc_now,
    verify_untouched,
)
from validation import METRICS, artist_macro, song_metrics

ARCHIVED_HISTORY_PATH = RUN_DIR / "validation_history.json"
CACHE_SCHEMA_VERSION = 1
STAGE1_CACHE_PATH = SEAL_EXP15_DIR / "stage1_cache.json"
STAGE2_CACHE_PATH = SEAL_EXP15_DIR / "stage2_cache.json"
STAGE3_CACHE_PATH = SEAL_EXP15_DIR / "stage3_cache.json"


def _json_sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_json_strict(path: Path, payload: dict) -> None:
    text = json.dumps(_json_sanitize(payload), indent=2, allow_nan=False) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _config_sha256(cfg: dict) -> str:
    canonical = json.dumps(_json_sanitize(cfg), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _save_stage_cache(
    path: Path,
    stage: str,
    checkpoint_sha256: str,
    config_sha256: str,
    payload: dict,
) -> None:
    _write_json_strict(
        path,
        {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "stage": stage,
            "saved_at_utc": utc_now(),
            "checkpoint_sha256": checkpoint_sha256,
            "config_sha256": config_sha256,
            "payload": payload,
        },
    )


def _load_stage_cache(
    path: Path,
    stage: str,
    checkpoint_sha256: str,
    config_sha256: str,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        print(f"Cache ignored for {stage} ({path.name} unreadable: {exc})", flush=True)
        return None
    if (
        not isinstance(data, dict)
        or data.get("cache_schema_version") != CACHE_SCHEMA_VERSION
        or data.get("stage") != stage
        or data.get("checkpoint_sha256") != checkpoint_sha256
        or data.get("config_sha256") != config_sha256
        or not isinstance(data.get("payload"), dict)
    ):
        print(f"Cache invalidated for {stage} ({path.name} key/schema mismatch)", flush=True)
        return None
    return data["payload"]


def _finite_mean(values: list) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _assert_mixture_consistent(mix: np.ndarray, pred_v: np.ndarray, pred_i: np.ndarray) -> float:
    residual = float(np.abs(pred_v + pred_i - mix).max())
    limit = 2e-5 * max(1.0, float(np.abs(mix).max()))
    if not math.isfinite(residual) or residual > limit:
        raise ValueError(f"Mixture consistency violated: residual={residual:.3e} > limit={limit:.3e}")
    return residual


@torch.inference_mode()
def predict_song_2s(
    model: torch.nn.Module,
    mix: np.ndarray,
    device: torch.device,
    hop_seconds: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministic 2s-hop positive-Hann OverlapAdd inference matching Exp10 validation."""
    if model.training:
        raise ValueError("Evaluation requires eval()-mode model")
    if mix.ndim != 2 or mix.shape[0] != 2:
        raise ValueError(f"Expected stereo mix [2, N], got {mix.shape}")

    overlap_ratio = 1.0 - (hop_seconds * RATE) / SEGMENT
    starts = chunk_starts(mix.shape[1], SEGMENT, overlap_ratio)
    accumulator = OverlapAdd(2, mix.shape[1], SEGMENT, len(starts) > 1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    with sdpa_kernel(BACKENDS), torch.autocast(device.type, enabled=False):
        for start in starts:
            wave = torch.from_numpy(chunk_batch(mix, [start], SEGMENT))
            pred, _ = model(wave.to(device))
            accumulator.add(pred[0].cpu().numpy(), start)

    pred_v = accumulator.finish().astype(np.float32, copy=False)
    pred_i = (mix - pred_v).astype(np.float32, copy=False)
    _assert_mixture_consistent(mix, pred_v, pred_i)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device) / MIB
        peak_res = torch.cuda.max_memory_reserved(device) / MIB
    else:
        peak_alloc = 0.0
        peak_res = 0.0

    perf = {
        "chunks": len(starts),
        "inference_seconds": perf_counter() - started,
        "peak_gpu_allocated_mib": float(peak_alloc),
        "peak_gpu_reserved_mib": float(peak_res),
    }
    return pred_v, pred_i, perf


def blend_predictions(
    mix: np.ndarray,
    pred_v_raw: np.ndarray,
    pred_v_ema: np.ndarray,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convex combination alpha*Raw + (1 - alpha)*EMA with exact mixture consistency."""
    pred_v = (alpha * pred_v_raw.astype(np.float64) + (1.0 - alpha) * pred_v_ema.astype(np.float64)).astype(np.float32)
    pred_i = (mix.astype(np.float64) - pred_v.astype(np.float64)).astype(np.float32)
    _assert_mixture_consistent(mix, pred_v, pred_i)
    return pred_v, pred_i


@torch.inference_mode()
def predict_channel_swap_tta(
    model: torch.nn.Module,
    mix: np.ndarray,
    device: torch.device,
    pred_v_base: np.ndarray | None = None,
    hop_seconds: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stereo channel-swap equivariance TTA: 0.5*(f(L,R) + swap(f(R,L)))."""
    perf_base = {"chunks": 0, "inference_seconds": 0.0, "peak_gpu_allocated_mib": 0.0, "peak_gpu_reserved_mib": 0.0}
    if pred_v_base is None:
        pred_v_base, _, perf_base = predict_song_2s(model, mix, device, hop_seconds=hop_seconds)

    swapped_mix = np.ascontiguousarray(mix[::-1])
    pred_v_swap_raw, _, perf_swap = predict_song_2s(model, swapped_mix, device, hop_seconds=hop_seconds)
    pred_v_unswapped = np.ascontiguousarray(pred_v_swap_raw[::-1])

    pred_v = (0.5 * (pred_v_base.astype(np.float64) + pred_v_unswapped.astype(np.float64))).astype(np.float32)
    pred_i = (mix.astype(np.float64) - pred_v.astype(np.float64)).astype(np.float32)
    _assert_mixture_consistent(mix, pred_v, pred_i)

    perf = {
        "chunks": int(perf_base["chunks"] + perf_swap["chunks"]),
        "inference_seconds": float(perf_base["inference_seconds"] + perf_swap["inference_seconds"]),
        "peak_gpu_allocated_mib": float(max(perf_base["peak_gpu_allocated_mib"], perf_swap["peak_gpu_allocated_mib"])),
        "peak_gpu_reserved_mib": float(max(perf_base["peak_gpu_reserved_mib"], perf_swap["peak_gpu_reserved_mib"])),
    }
    return pred_v, pred_i, perf


@torch.inference_mode()
def predict_polarity_flip_tta(
    model: torch.nn.Module,
    mix: np.ndarray,
    device: torch.device,
    pred_v_base: np.ndarray | None = None,
    hop_seconds: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Polarity-flip equivariance TTA: 0.5*(f(x) - f(-x))."""
    perf_base = {"chunks": 0, "inference_seconds": 0.0, "peak_gpu_allocated_mib": 0.0, "peak_gpu_reserved_mib": 0.0}
    if pred_v_base is None:
        pred_v_base, _, perf_base = predict_song_2s(model, mix, device, hop_seconds=hop_seconds)

    neg_mix = np.ascontiguousarray(-mix)
    pred_v_neg_raw, _, perf_neg = predict_song_2s(model, neg_mix, device, hop_seconds=hop_seconds)
    pred_v_flipped = -pred_v_neg_raw

    pred_v = (0.5 * (pred_v_base.astype(np.float64) + pred_v_flipped.astype(np.float64))).astype(np.float32)
    pred_i = (mix.astype(np.float64) - pred_v.astype(np.float64)).astype(np.float32)
    _assert_mixture_consistent(mix, pred_v, pred_i)

    perf = {
        "chunks": int(perf_base["chunks"] + perf_neg["chunks"]),
        "inference_seconds": float(perf_base["inference_seconds"] + perf_neg["inference_seconds"]),
        "peak_gpu_allocated_mib": float(max(perf_base["peak_gpu_allocated_mib"], perf_neg["peak_gpu_allocated_mib"])),
        "peak_gpu_reserved_mib": float(max(perf_base["peak_gpu_reserved_mib"], perf_neg["peak_gpu_reserved_mib"])),
    }
    return pred_v, pred_i, perf


def _check_parity_row(actual: dict, expected: dict, atol: float, arm_name: str, uuid_str: str) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for field, target in expected.items():
        if field not in actual:
            raise KeyError(f"Missing archived field {field} for {arm_name} {uuid_str}")
        if isinstance(target, float):
            err = abs(float(actual[field]) - target)
            deltas[field] = err
            if err > atol:
                raise ValueError(
                    f"Parity failure for {arm_name} {uuid_str} field {field}: "
                    f"actual={actual[field]}, expected={target}, delta={err:.3e} > {atol:.3e}"
                )
        else:
            if actual[field] != target:
                raise ValueError(
                    f"Exact field mismatch for {arm_name} {uuid_str} field {field}: "
                    f"actual={actual[field]!r} != expected={target!r}"
                )
    return deltas


def _assert_all_finite_song_row(row: dict, label: str) -> None:
    check_keys = (
        "vocal_sdr_db",
        "instrumental_sdr_db",
        "v_side_sdr_db",
        "i_side_sdr_db",
        "abs_vocal_bleed_coeff",
        "signed_vocal_bleed_coeff",
        "mixture_max_abs",
        "vocal_si_sdr_db",
        "instrumental_si_sdr_db",
        "inst_to_vocal_bleed_coeff",
    )
    for k in check_keys:
        val = row.get(k)
        if val is None or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite metric {k}={val} in {label}")


def _make_batch_from_reader(reader, starts: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mixtures, vocals = [], []
    for off in starts:
        mix_w, voc_w, _ = reader(off, SEGMENT)
        mixtures.append(mix_w.T)
        vocals.append(voc_w.T)
    x = torch.from_numpy(np.stack(mixtures)).to(device=device, dtype=torch.float32)
    v = torch.from_numpy(np.stack(vocals)).to(device=device, dtype=torch.float32)
    return x, v


def _peak_memory_dict(device: torch.device) -> dict[str, float]:
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    alloc = torch.cuda.max_memory_allocated(device)
    res = torch.cuda.max_memory_reserved(device)
    return {
        "free_vram_gib": float(free / GIB),
        "total_vram_gib": float(total / GIB),
        "peak_allocated_gib": float(alloc / GIB),
        "peak_reserved_gib": float(res / GIB),
        "peak_allocated_mib": float(alloc / MIB),
        "peak_reserved_mib": float(res / MIB),
    }


def _check_memory_guard(device: torch.device, guard_gib: float, phase: str) -> dict[str, float]:
    mem = _peak_memory_dict(device)
    if mem["peak_reserved_gib"] > guard_gib:
        raise RuntimeError(
            f"CUDA memory guard exceeded during {phase}: "
            f"{mem['peak_reserved_gib']:.3f} GiB > {guard_gib:.3f} GiB"
        )
    return mem


def run_preflight(cfg: dict) -> dict:
    total_start = perf_counter()
    seal_info = seal_verify(cfg)
    runtime_info = configure_deterministic_runtime(cfg["seed"])
    device = torch.device("cuda", runtime_info["device_index"])
    roster = load_exp10_roster()
    ckpt_state, ckpt_digests = load_frozen_checkpoint(cfg)
    archive_path = resolve_moisesdb_archive(cfg, roster)

    history = read_json(ARCHIVED_HISTORY_PATH)
    step24k = history[-1]
    if step24k["step"] != cfg["checkpoint_step"]:
        raise ValueError(f"Expected step {cfg['checkpoint_step']} at end of validation_history.json")

    development = roster["development"]
    dev_ids = list(development.keys())
    song0_uuid = dev_ids[0]
    assert_allowed_uuid(song0_uuid, roster, role="development")

    model = Separator(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    raw_weights = ckpt_state["raw_model"]
    ema_weights = ckpt_state["ema"]["weights"]

    # Warmup forward pass on device
    with sdpa_kernel(BACKENDS), torch.autocast(device.type, enabled=False), torch.inference_mode():
        warm_v, _ = model(torch.zeros((1, 2, SEGMENT), dtype=torch.float32, device=device))
        if not bool(warm_v.isfinite().all()):
            raise RuntimeError("Non-finite CUDA warmup output")
        del warm_v
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    with open_references(development, song0_uuid) as refs:
        vocals0, inst0 = (np.ascontiguousarray(r.T) for r in refs)
    mix0 = vocals0 + inst0

    parity_results = {}
    song0_extended = {}
    for arm_name, state_dict in (("raw", raw_weights), ("ema", ema_weights)):
        model.load_state_dict(state_dict, strict=True)
        pred_v, pred_i, perf = predict_song_2s(model, mix0, device, hop_seconds=cfg["hop_seconds"])
        base_metrics = song_metrics(mix0, vocals0, inst0, pred_v, pred_i)
        row = {
            "uuid": song0_uuid,
            "artist_key": development[song0_uuid]["artist_key"],
            "chunks": perf["chunks"],
            **base_metrics,
        }
        archived_row = step24k["validation"][arm_name]["songs"][0]
        deltas = _check_parity_row(row, archived_row, cfg["parity_atol"], arm_name, song0_uuid)
        ext = extended_song_diagnostics(mix0, vocals0, inst0, pred_v, pred_i)
        prof = band62_and_stereo_profile(mix0, vocals0, pred_v, device=device)
        parity_results[arm_name] = {
            "uuid": song0_uuid,
            "chunks": perf["chunks"],
            "inference_seconds": perf["inference_seconds"],
            "max_abs_parity_delta": float(max(deltas.values())),
            "field_parity_deltas": deltas,
            "base_metrics": base_metrics,
        }
        song0_extended[arm_name] = {
            "vocal_si_sdr_db": ext["vocal_si_sdr_db"],
            "instrumental_si_sdr_db": ext["instrumental_si_sdr_db"],
            "active_only_v_side_sdr_db": ext["active_inactive_side"]["active_only_v_side_sdr_db"],
            "inactive_side_error_fraction": ext["active_inactive_side"]["inactive_side_error_fraction"],
            "dead_zone_pos_0_to_0p05_fraction": ext["pj_histogram"]["dead_zone_pos_0_to_0p05_fraction"],
            "overall_ipd_error": prof["overall"]["ipd_error"],
        }
        del pred_v, pred_i

    # Step 3: Verify read-only mask extraction helper on song 0 first chunk
    model.load_state_dict(raw_weights, strict=True)
    sample_crop = torch.from_numpy(chunk_batch(mix0, [0], SEGMENT)).to(device)
    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast(device.type, enabled=False):
        mask_out = extract_prediction_and_mask(model, sample_crop)
    if mask_out["reconstruction_max_abs_error"] > cfg["parity_atol"]:
        raise ValueError(
            f"Mask reconstruction parity failed: {mask_out['reconstruction_max_abs_error']:.3e} > {cfg['parity_atol']}"
        )
    leftover_hooks = sum(len(head._forward_hooks) for head in model.readout)
    if leftover_hooks != 0:
        raise RuntimeError(f"Mask extraction left {leftover_hooks} forward hooks attached")
    mask_check = {
        "reconstruction_max_abs_error": float(mask_out["reconstruction_max_abs_error"]),
        "mask_shape": list(mask_out["mask"].shape),
        "leftover_forward_hooks": int(leftover_hooks),
    }
    del sample_crop, mask_out, vocals0, inst0, mix0

    # Step 4: Stage 1 approved training song in auto-cleaned temp dir and probe B=4 batch
    train_uuid = sorted(roster["train"].keys())[0]
    assert_allowed_uuid(train_uuid, roster, role="train")
    stage_started = perf_counter()
    with stage_single_train_song(archive_path, roster, train_uuid) as (shard, staged, stage_dir):
        stage_dir_during = stage_dir.exists()
        frames = int(staged["frames"])
        rng = random.Random(cfg["seed"])
        max_start = max(0, frames - SEGMENT)
        starts = [rng.randrange(max_start + 1) for _ in range(cfg["batch_size"])]
        with shard.reader(train_uuid) as reader:
            x_batch, v_batch = _make_batch_from_reader(reader, starts, device)
    stage_elapsed = perf_counter() - stage_started
    if not stage_dir_during or stage_dir.exists():
        raise RuntimeError("Temporary staging directory lifecycle check failed")

    probe_started = perf_counter()
    grad_probe = measure_batch_gradients(model, x_batch, v_batch, resolutions=tuple(cfg["mr_stft_resolutions"]))
    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast(device.type, enabled=False):
        batch_mask_out = extract_prediction_and_mask(model, x_batch)
    cirm_probe = cirm_saturation_audit(x_batch, v_batch, batch_mask_out["mask"])
    boundary_probe = boundary_and_scale_audit(model, x_batch, v_batch, scale_factors=cfg["scale_factors"])
    probe_elapsed = perf_counter() - probe_started

    del x_batch, v_batch, batch_mask_out
    mem_stats = _check_memory_guard(device, cfg["memory_guard_gib"], "preflight")
    untouched_info = verify_untouched()
    total_elapsed = perf_counter() - total_start

    # Compute transparent full-run resource estimates WITHOUT extrapolating quality metrics
    song0_chunks = parity_results["raw"]["chunks"]
    sec_per_chunk = parity_results["raw"]["inference_seconds"] / max(song0_chunks, 1)
    total_dev_frames = sum(int(row["frames"]) for row in development.values())
    total_dev_chunks = sum(
        len(chunk_starts(int(row["frames"]), SEGMENT, 1.0 - (cfg["hop_seconds"] * RATE) / SEGMENT))
        for row in development.values()
    )
    # 4 unique model passes across dev panel: Raw, EMA, Raw-Swap, Raw-Polarity (blend reuses Raw & EMA)
    est_stage1_inference_s = float(4 * total_dev_chunks * sec_per_chunk)
    est_stage2_staging_s = float(60 * stage_elapsed)
    est_stage2_eval_s = float(2 * 16 * (total_dev_chunks / 16) * sec_per_chunk)
    est_stage3_probe_s = float(2 * 3 * cfg["gradient_batches_per_stratum"] * probe_elapsed)
    est_total_s = est_stage1_inference_s + est_stage2_staging_s + est_stage2_eval_s + est_stage3_probe_s

    report = {
        "mode": "preflight",
        "timestamp_utc": utc_now(),
        "seal": seal_info,
        "checkpoint_digests": ckpt_digests,
        "runtime": runtime_info,
        "archive_path": str(archive_path),
        "song0_parity": parity_results,
        "song0_extended_sanity": song0_extended,
        "mask_extraction_check": mask_check,
        "train_batch_probe_summary": {
            "train_uuid": train_uuid,
            "batch_size": cfg["batch_size"],
            "starts": starts,
            "staging_temp_cleaned": not stage_dir.exists(),
            "output_grad_l2": grad_probe["output_grad_l2"],
            "param_grad_l2": grad_probe["param_grad_l2"],
            "cirm_active_tf_bins": cirm_probe["active_tf_bins"],
            "cirm_oracle_cap2_vs_cap4_sdr_loss_db": cirm_probe["oracle_cap2_vs_cap4_sdr_loss_db"],
            "boundary_edge_to_interior_ratio": boundary_probe["edge_to_interior_rmse_ratio"],
        },
        "measured_preflight_resources": {
            "total_preflight_seconds": float(total_elapsed),
            "song0_raw_inference_seconds": float(parity_results["raw"]["inference_seconds"]),
            "song0_ema_inference_seconds": float(parity_results["ema"]["inference_seconds"]),
            "single_train_song_stage_seconds": float(stage_elapsed),
            "single_batch_probe_seconds": float(probe_elapsed),
            "total_dev_frames": int(total_dev_frames),
            "total_dev_2s_chunks_per_pass": int(total_dev_chunks),
            "cuda_memory": mem_stats,
            "memory_guard_gib": float(cfg["memory_guard_gib"]),
            "disk_free_gib": float(runtime_info["free_disk_gib"]),
        },
        "estimated_full_run_resources": {
            "estimation_basis": (
                "Timing scaled linearly from measured song-0 per-chunk inference time, single-song ZIP staging time, "
                "and single-batch gradient/audit probe time. Peak VRAM reflects single-song evaluation and uncheckpointed B=4 probe."
            ),
            "estimated_stage1_dev_5arms_seconds": est_stage1_inference_s,
            "estimated_stage2_60song_staging_seconds": est_stage2_staging_s,
            "estimated_stage2_16artist_train_eval_seconds": est_stage2_eval_s,
            "estimated_stage3_48_gradient_probes_seconds": est_stage3_probe_s,
            "estimated_total_seconds": float(est_total_s),
            "estimated_total_minutes": float(est_total_s / 60.0),
            "estimated_peak_vram_reserved_gib": float(mem_stats["peak_reserved_gib"]),
            "estimated_peak_temp_disk_gib": 1.2,
        },
        "untouched_verification": untouched_info,
    }
    _write_json_strict(SEAL_EXP15_DIR / "preflight_report.json", report)
    return report


def _aggregate_band_profiles(song_profiles: list[dict]) -> dict:
    def _agg_list(items: list[dict], key_field: str) -> list[dict]:
        out = []
        n_items = len(items[0])
        for idx in range(n_items):
            rows = [it[idx] for it in items]
            err_e = sum(r["err_energy"] for r in rows)
            ref_e = sum(r["ref_energy"] for r in rows)
            mix_e = sum(r["mix_energy"] for r in rows)
            mid_err_e = sum(r["mid_error_energy"] for r in rows)
            mid_ref_e = sum(r["mid_ref_energy"] for r in rows)
            side_err_e = sum(r["side_error_energy"] for r in rows)
            side_ref_e = sum(r["side_ref_energy"] for r in rows)
            ipd_num = sum(r["ipd_weighted_num"] for r in rows)
            ipd_den = sum(r["ipd_weight_den"] for r in rows)
            tf_bins = sum(r["tf_bins"] for r in rows)
            base = {k: rows[0][k] for k in rows[0] if k in (key_field, "name", "width", "band_start", "band_end", "bin_start", "bin_end", "freq_hz_start", "freq_hz_end")}
            out.append({
                **base,
                "rel_complex_mse": float(err_e / max(ref_e, 1e-12)),
                "rel_mix_complex_mse": float(err_e / max(mix_e, 1e-12)),
                "mid_error": float(math.sqrt(mid_err_e / max(tf_bins, 1))),
                "side_error": float(math.sqrt(side_err_e / max(tf_bins, 1))),
                "mid_rel_error": float(mid_err_e / max(mid_ref_e, 1e-12)),
                "side_rel_error": float(side_err_e / max(side_ref_e, 1e-12)),
                "side_error_share": float(side_err_e / max(mid_err_e + side_err_e, 1e-12)),
                "ipd_error": float(ipd_num / max(ipd_den, 1e-12)) if ipd_den > 0.0 else 0.0,
            })
        return out

    return {
        "bands": _agg_list([p["bands"] for p in song_profiles], "band_index"),
        "groups": _agg_list([p["groups"] for p in song_profiles], "group_index"),
        "overall": _agg_list([[p["overall"]] for p in song_profiles], "bin_start")[0],
    }


def _aggregate_arm_summary(song_rows: list[dict], song_profiles: list[dict], eps: float = 1e-8) -> dict:
    macro = artist_macro(song_rows)
    by_artist = defaultdict(list)
    for row in song_rows:
        by_artist[row["artist_key"]].append(row)

    extra_keys = (
        "vocal_si_sdr_db",
        "instrumental_si_sdr_db",
        "signed_vocal_bleed_coeff",
        "inst_to_vocal_bleed_coeff",
        "active_only_v_side_sdr_db",
        "full_v_side_sdr_db",
        "inactive_side_error_fraction",
        "inactive_pred_side_rms",
        "active_sample_fraction",
        "dead_zone_pos_0_to_0p05_fraction",
        "dead_zone_pos_0_to_0p05_energy_share",
    )
    artist_extra_means = {}
    for k in extra_keys:
        artist_extra_means[k] = float(
            np.mean([np.mean([r[k] for r in by_artist[a]]) for a in sorted(by_artist)])
        )

    # Pooled active/inactive Side partition across all 16 songs
    tot_framed_err = sum(r["active_inactive_side"]["framed_side_error_energy"] for r in song_rows)
    tot_act_err = sum(r["active_inactive_side"]["active_side_error_energy"] for r in song_rows)
    tot_inact_err = sum(r["active_inactive_side"]["inactive_side_error_energy"] for r in song_rows)
    tot_frames = sum(r["active_inactive_side"]["total_1s_frames"] for r in song_rows)
    tot_act_frames = sum(r["active_inactive_side"]["active_1s_frames"] for r in song_rows)

    pooled_threshold_inact_fracs = {}
    for th_key in ("-45.0", "-55.0", "-80.0"):
        n_inact = sum(r["active_inactive_side"]["inactive_by_threshold"][th_key]["inactive_frames"] for r in song_rows)
        e_inact = sum(r["active_inactive_side"]["inactive_by_threshold"][th_key]["inactive_side_error_energy"] for r in song_rows)
        pooled_threshold_inact_fracs[th_key] = {
            "inactive_frames": int(n_inact),
            "inactive_frame_fraction": float(n_inact / max(tot_frames, 1)),
            "inactive_side_error_fraction": float(e_inact / max(tot_framed_err, eps)),
        }

    # Pooled P_j histogram across all active 1s frames
    tot_pj_act = sum(r["pj_histogram"]["active_frames"] for r in song_rows)
    tot_pj_energy = sum(r["pj_histogram"]["active_energies_sum"] for r in song_rows)
    pj_counts = {lbl: sum(r["pj_histogram"]["counts"][lbl] for r in song_rows) for lbl in PJ_BIN_LABELS}
    pj_energies = {lbl: sum(r["pj_histogram"]["bin_energy_sums"][lbl] for r in song_rows) for lbl in PJ_BIN_LABELS}

    per_artist = {}
    for artist in sorted(by_artist):
        rows = by_artist[artist]
        per_artist[artist] = {
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "vocal_sdr_db",
                "vocal_si_sdr_db",
                "instrumental_sdr_db",
                "instrumental_si_sdr_db",
                "v_side_sdr_db",
                "active_only_v_side_sdr_db",
                "i_side_sdr_db",
                "abs_vocal_bleed_coeff",
                "signed_vocal_bleed_coeff",
                "inactive_side_error_fraction",
                "dead_zone_pos_0_to_0p05_fraction",
            )
        }

    return {
        "artist_macro": {**macro, **artist_extra_means},
        "per_artist": per_artist,
        "pooled_side_partition": {
            "total_1s_frames": int(tot_frames),
            "active_1s_frames": int(tot_act_frames),
            "active_frame_fraction": float(tot_act_frames / max(tot_frames, 1)),
            "framed_side_error_energy": float(tot_framed_err),
            "active_side_error_energy": float(tot_act_err),
            "inactive_side_error_energy": float(tot_inact_err),
            "inactive_side_error_fraction": float(tot_inact_err / max(tot_framed_err, eps)),
            "by_threshold": pooled_threshold_inact_fracs,
        },
        "pooled_pj_histogram": {
            "active_frames": int(tot_pj_act),
            "counts": pj_counts,
            "frame_fractions": {lbl: float(pj_counts[lbl] / max(tot_pj_act, 1)) for lbl in PJ_BIN_LABELS},
            "energy_shares": {lbl: float(pj_energies[lbl] / max(tot_pj_energy, eps)) for lbl in PJ_BIN_LABELS},
            "dead_zone_pos_0_to_0p05_fraction": float(pj_counts["(0.0, 0.05]"] / max(tot_pj_act, 1)),
            "dead_zone_pos_0_to_0p05_energy_share": float(pj_energies["(0.0, 0.05]"] / max(tot_pj_energy, eps)),
        },
        "stereo_profile": _aggregate_band_profiles(song_profiles),
        "songs": [
            {
                k: v
                for k, v in r.items()
                if k not in ("active_inactive_side", "pj_histogram")
            }
            for r in song_rows
        ],
    }


def _select_train_panel_and_stream_manifest(
    archive_path: Path,
    roster: dict,
    cfg: dict,
    model_raw: Separator,
    model_ema: Separator,
    device: torch.device,
) -> dict:
    """Stream all 60 train songs one-at-a-time for RMS/SNR manifest + 16-artist train panel."""
    train = roster["train"]
    by_artist = defaultdict(list)
    for uuid_str, row in sorted(train.items()):
        by_artist[row["artist_key"]].append(uuid_str)

    rng = random.Random(cfg["seed"])
    selected_artists = rng.sample(sorted(by_artist.keys()), cfg["train_panel_artists"])
    panel_uuids = {rng.choice(sorted(by_artist[art])): art for art in selected_artists}

    thresholds = tuple(float(t) for t in cfg["inactive_thresholds_dbfs"])
    rms_all = []
    manifest_songs = []
    crops_by_stratum: dict[str, list[dict]] = {"silent_quiet": [], "low_snr": [], "mid_high_snr": []}

    panel_rows: dict[str, list[dict]] = {"raw": [], "ema": []}
    panel_cirm_rows = []
    panel_boundary_rows = []

    print(f"Stage 2: streaming 60 train songs (16-artist eval panel: {len(panel_uuids)} songs)...", flush=True)
    for idx, uuid_str in enumerate(sorted(train.keys()), start=1):
        with stage_single_train_song(archive_path, roster, uuid_str) as (shard, staged, _):
            frames = int(staged["frames"])
            n_sec = frames // RATE
            n_crops = frames // SEGMENT
            song_rms_list = []

            with shard.reader(uuid_str) as reader:
                # Stream 1s frames
                for sec_idx in range(n_sec):
                    mix_1s, voc_1s, inst_1s = reader(sec_idx * RATE, RATE)
                    v_rms = float(np.sqrt(np.mean(voc_1s.astype(np.float64) ** 2)))
                    song_rms_list.append(v_rms)
                    rms_all.append(v_rms)

                # Inspect non-overlapping 4s candidate crops for Stage 3 gradient stratification
                for crop_idx in range(n_crops):
                    off = crop_idx * SEGMENT
                    _, voc_4s, inst_4s = reader(off, SEGMENT)
                    v_sec = voc_4s.astype(np.float64).reshape(4, RATE, 2)
                    v_sec_rms = np.sqrt(np.mean(v_sec ** 2, axis=(1, 2)))
                    inact_45 = int(np.sum(v_sec_rms < 10.0 ** (-45.0 / 20.0)))
                    v_pow = float(np.sum(voc_4s.astype(np.float64) ** 2))
                    i_pow = float(np.sum(inst_4s.astype(np.float64) ** 2))
                    v_dbfs = float(10.0 * math.log10((v_pow / max(voc_4s.size, 1)) + 1e-12))
                    snr_db = float(10.0 * math.log10((v_pow + 1e-12) / (i_pow + 1e-12)))

                    entry = {
                        "uuid": uuid_str,
                        "artist_key": train[uuid_str]["artist_key"],
                        "offset": int(off),
                        "vocal_dbfs": v_dbfs,
                        "snr_db": snr_db,
                        "inactive_45_seconds": inact_45,
                    }
                    if v_dbfs < -35.0 or inact_45 >= 2:
                        crops_by_stratum["silent_quiet"].append(entry)
                    elif snr_db < -3.0:
                        crops_by_stratum["low_snr"].append(entry)
                    else:
                        crops_by_stratum["mid_high_snr"].append(entry)

                # If this song is in the 16-artist train panel, run full 2s-hop Raw/EMA eval + 4s crop audits
                if uuid_str in panel_uuids:
                    mix_full, voc_full, inst_full = reader(0, frames)
                    mix_c = np.ascontiguousarray(mix_full.T)
                    voc_c = np.ascontiguousarray(voc_full.T)
                    inst_c = np.ascontiguousarray(inst_full.T)

                    for arm_name, mdl in (("raw", model_raw), ("ema", model_ema)):
                        pv, pi, _ = predict_song_2s(mdl, mix_c, device, hop_seconds=cfg["hop_seconds"])
                        sm = song_metrics(mix_c, voc_c, inst_c, pv, pi)
                        ext = extended_song_diagnostics(mix_c, voc_c, inst_c, pv, pi, thresholds_dbfs=thresholds)
                        row = {
                            "uuid": uuid_str,
                            "artist_key": train[uuid_str]["artist_key"],
                            **sm,
                            **ext,
                            "active_only_v_side_sdr_db": ext["active_inactive_side"]["active_only_v_side_sdr_db"],
                            "full_v_side_sdr_db": ext["active_inactive_side"]["full_v_side_sdr_db"],
                            "inactive_side_error_fraction": ext["active_inactive_side"]["inactive_side_error_fraction"],
                            "inactive_pred_side_rms": ext["active_inactive_side"]["inactive_pred_side_rms"],
                            "active_sample_fraction": ext["active_inactive_side"]["active_sample_fraction"],
                            "dead_zone_pos_0_to_0p05_fraction": ext["pj_histogram"]["dead_zone_pos_0_to_0p05_fraction"],
                            "dead_zone_pos_0_to_0p05_energy_share": ext["pj_histogram"]["dead_zone_pos_0_to_0p05_energy_share"],
                        }
                        panel_rows[arm_name].append(row)

                    # One deterministic crop for cIRM & boundary/scale audit
                    crop_off = rng.randrange(max(1, frames - SEGMENT + 1))
                    x_c = torch.from_numpy(mix_c[:, crop_off:crop_off + SEGMENT][None]).to(device=device, dtype=torch.float32)
                    v_c = torch.from_numpy(voc_c[:, crop_off:crop_off + SEGMENT][None]).to(device=device, dtype=torch.float32)
                    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast(device.type, enabled=False):
                        m_out = extract_prediction_and_mask(model_raw, x_c)
                    cirm_res = cirm_saturation_audit(x_c, v_c, m_out["mask"])
                    bnd_res = boundary_and_scale_audit(model_raw, x_c, v_c, scale_factors=cfg["scale_factors"])
                    panel_cirm_rows.append({"uuid": uuid_str, **cirm_res})
                    panel_boundary_rows.append({"uuid": uuid_str, **bnd_res})
                    del x_c, v_c, m_out, mix_full, voc_full, inst_full, mix_c, voc_c, inst_c

            song_rms_arr = np.asarray(song_rms_list, dtype=np.float64)
            manifest_songs.append({
                "uuid": uuid_str,
                "artist_key": train[uuid_str]["artist_key"],
                "frames": frames,
                "total_1s_frames": len(song_rms_list),
                "inactive_fractions": {
                    f"{th:.1f}": float(np.mean(song_rms_arr < 10.0 ** (th / 20.0)))
                    for th in thresholds
                },
            })
        if idx % 15 == 0 or idx == len(train):
            print(f"  Stage 2 progress: {idx}/{len(train)} songs processed", flush=True)

    rms_np = np.asarray(rms_all, dtype=np.float64)
    g80, g55, g45 = (10.0 ** (-80.0 / 20.0), 10.0 ** (-55.0 / 20.0), 10.0 ** (-45.0 / 20.0))
    pooled_manifest = {
        "total_songs": len(train),
        "total_1s_frames": int(rms_np.size),
        "inactive_fractions": {f"{th:.1f}": float(np.mean(rms_np < 10.0 ** (th / 20.0))) for th in thresholds},
        "dbfs_shell_fractions": {
            "below_-80_dbfs": float(np.mean(rms_np < g80)),
            "between_-80_and_-55_dbfs": float(np.mean((rms_np >= g80) & (rms_np < g55))),
            "between_-55_and_-45_dbfs": float(np.mean((rms_np >= g55) & (rms_np < g45))),
            "active_at_or_above_-45_dbfs": float(np.mean(rms_np >= g45)),
        },
        "stratum_crop_pool_counts": {k: len(v) for k, v in crops_by_stratum.items()},
        "songs": manifest_songs,
    }

    train_macro = {}
    for arm in ("raw", "ema"):
        macro_bundle = safe_artist_macro(panel_rows[arm])
        train_macro[arm] = {
            "artist_macro": macro_bundle["artist_macro"],
            "valid_artist_counts": macro_bundle["valid_artist_counts"],
            "missing_metric_artists": macro_bundle["missing_metric_artists"],
            "vocal_si_sdr_db": _finite_mean([r["vocal_si_sdr_db"] for r in panel_rows[arm]]),
            "active_only_v_side_sdr_db": _finite_mean([r["active_only_v_side_sdr_db"] for r in panel_rows[arm]]),
            "inactive_side_error_fraction": _finite_mean([r["inactive_side_error_fraction"] for r in panel_rows[arm]]),
            "dead_zone_pos_0_to_0p05_fraction": _finite_mean([r["dead_zone_pos_0_to_0p05_fraction"] for r in panel_rows[arm]]),
            "songs": [
                {k: v for k, v in r.items() if k not in ("active_inactive_side", "pj_histogram")}
                for r in panel_rows[arm]
            ],
        }

    cirm_summary = {
        "n_crops": len(panel_cirm_rows),
        "median_ideal_p95": float(np.median([r["ideal_mag_quantiles"]["p95"] for r in panel_cirm_rows])),
        "median_ideal_p99": float(np.median([r["ideal_mag_quantiles"]["p99"] for r in panel_cirm_rows])),
        "mean_ideal_gt_2p0": float(np.mean([r["ideal_exceed_fractions"]["gt_2.0"] for r in panel_cirm_rows])),
        "mean_ideal_gt_4p0": float(np.mean([r["ideal_exceed_fractions"]["gt_4.0"] for r in panel_cirm_rows])),
        "mean_pred_gt_1p5": float(np.mean([r["pred_exceed_fractions"]["gt_1.5"] for r in panel_cirm_rows])),
        "mean_oracle_cap2_vs_cap4_sdr_loss_db": float(
            np.mean([r["oracle_cap2_vs_cap4_sdr_loss_db"] for r in panel_cirm_rows if r["oracle_cap2_vs_cap4_sdr_loss_db"] is not None])
        ),
        "per_crop": panel_cirm_rows,
    }

    boundary_summary = {
        "n_crops": len(panel_boundary_rows),
        "mean_edge_to_interior_rmse_ratio": float(np.mean([r["edge_to_interior_rmse_ratio"] for r in panel_boundary_rows])),
        "scale_factors": cfg["scale_factors"],
        "mean_equivariance_rel_rms_by_scale": {
            str(s): float(
                np.mean([next(sr["equivariance_rel_rms"] for sr in r["scale_equivariance"] if sr["scale_factor"] == s) for r in panel_boundary_rows])
            )
            for s in cfg["scale_factors"]
        },
        "per_crop": panel_boundary_rows,
    }

    return {
        "manifest": pooled_manifest,
        "train_panel": train_macro,
        "cirm_audit": cirm_summary,
        "boundary_and_scale_audit": boundary_summary,
        "crops_by_stratum": crops_by_stratum,
    }


def _stage_stratified_batches(
    archive_path: Path,
    roster: dict,
    crops_by_stratum: dict[str, list[dict]],
    cfg: dict,
) -> dict[str, list[tuple[list[dict], torch.Tensor, torch.Tensor]]]:
    rng = random.Random(cfg["seed"] + 1)
    batches_per = int(cfg["gradient_batches_per_stratum"])
    bsz = int(cfg["batch_size"])
    needed_count = batches_per * bsz

    selected_specs: dict[str, list[list[dict]]] = {}
    all_needed_by_uuid: dict[str, set[int]] = defaultdict(set)

    # Fallback pool if a stratum has fewer than needed_count crops
    all_pool = sorted(
        [c for lst in crops_by_stratum.values() for c in lst],
        key=lambda c: (c["uuid"], c["offset"]),
    )

    for stratum in ("silent_quiet", "low_snr", "mid_high_snr"):
        pool = list(crops_by_stratum[stratum])
        if len(pool) >= needed_count:
            chosen = rng.sample(pool, needed_count)
        else:
            chosen = list(pool)
            extra = [c for c in all_pool if c not in chosen]
            chosen.extend(rng.sample(extra, needed_count - len(chosen)))
        batches = [chosen[i * bsz:(i + 1) * bsz] for i in range(batches_per)]
        selected_specs[stratum] = batches
        for item in chosen:
            all_needed_by_uuid[item["uuid"]].add(item["offset"])

    crop_tensors: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for uuid_str in sorted(all_needed_by_uuid.keys()):
        with stage_single_train_song(archive_path, roster, uuid_str) as (shard, _, _):
            with shard.reader(uuid_str) as reader:
                for off in sorted(all_needed_by_uuid[uuid_str]):
                    mix_w, voc_w, _ = reader(off, SEGMENT)
                    crop_tensors[(uuid_str, off)] = (
                        np.ascontiguousarray(mix_w.T),
                        np.ascontiguousarray(voc_w.T),
                    )

    out: dict[str, list[tuple[list[dict], torch.Tensor, torch.Tensor]]] = {}
    for stratum, batches in selected_specs.items():
        out[stratum] = []
        for batch_meta in batches:
            xs = torch.from_numpy(np.stack([crop_tensors[(m["uuid"], m["offset"])][0] for m in batch_meta])).float()
            vs = torch.from_numpy(np.stack([crop_tensors[(m["uuid"], m["offset"])][1] for m in batch_meta])).float()
            out[stratum].append((batch_meta, xs, vs))
    return out


def _aggregate_gradient_probes(probes: list[dict]) -> dict:
    terms = ALL_PROBE_TERM_NAMES
    param_norms = {k: float(np.median([p["param_grad_l2"][k] for p in probes])) for k in terms}
    output_norms = {k: float(np.median([p["output_grad_l2"][k] for p in probes])) for k in terms}
    loss_medians = {k: float(np.median([p["loss_values"][k] for p in probes])) for k in terms}
    cos_param_mean = {
        a: {b: float(np.mean([p["param_cosine_matrix"][a][b] for p in probes])) for b in terms}
        for a in terms
    }
    cos_output_mean = {
        a: {b: float(np.mean([p["output_cosine_matrix"][a][b] for p in probes])) for b in terms}
        for a in terms
    }
    readout_band_mean = {
        k: np.mean(np.asarray([p["readout_band_grad_l2"][k] for p in probes]), axis=0).tolist()
        for k in terms
    }
    project_band_mean = {
        k: np.mean(np.asarray([p["project_band_grad_l2"][k] for p in probes]), axis=0).tolist()
        for k in terms
    }
    block_mean = {
        k: np.mean(np.asarray([p["block_grad_l2"][k] for p in probes]), axis=0).tolist()
        for k in terms
    }
    return {
        "n_batches": len(probes),
        "median_loss_values": loss_medians,
        "median_output_grad_l2": output_norms,
        "median_param_grad_l2": param_norms,
        "mean_output_cosine_matrix": cos_output_mean,
        "mean_param_cosine_matrix": cos_param_mean,
        "mean_readout_band_grad_l2": readout_band_mean,
        "mean_project_band_grad_l2": project_band_mean,
        "mean_block_grad_l2": block_mean,
    }


def _derive_calibrated_exp18_design(stage1: dict, stage2: dict, stage3: dict) -> dict:
    raw_dev = stage1["arms"]["raw"]["artist_macro"]
    tta_decisions = {}
    for arm_name in ("ema", "blend_raw_ema_0p5", "raw_channel_swap_tta", "raw_polarity_flip_tta"):
        perm = stage1["comparisons_vs_raw"][arm_name]["vocal_sdr_db"]
        bleed_perm = stage1["comparisons_vs_raw"][arm_name]["abs_vocal_bleed_coeff"]
        tta_decisions[arm_name] = {
            "vocal_sdr_delta_db": perm["mean_delta"],
            "exact_p_two_sided": perm["exact_p_two_sided"],
            "artists_improved": perm["artists_improved"],
            "bleed_delta": bleed_perm["mean_delta"],
            "recommended_for_inference": bool(perm["mean_delta"] >= 0.15 and perm["artists_improved"] >= 5 and bleed_perm["mean_delta"] <= 0.005),
        }

    # Calibrate candidate Exp18 loss weights using step-0 and step-24k median parameter gradient norms
    p24 = stage3["raw_step24000"]["overall"]["median_param_grad_l2"]
    p0 = stage3["seed909_step0"]["overall"]["median_param_grad_l2"]
    ref_total_24 = max(p24["exp10_total"], 1e-12)
    ref_total_0 = max(p0["exp10_total"], 1e-12)

    # Target relative gradient budget: asym_leak ~ 0.15 * exp10_total, inact_l2 ~ 0.10 * exp10_total, mr_ms ~ 0.25 * exp10_total
    def _cal(term: str, target_frac: float) -> dict:
        w24 = float(target_frac * ref_total_24 / max(p24[term], 1e-12))
        w0 = float(target_frac * ref_total_0 / max(p0[term], 1e-12))
        return {
            "target_param_grad_fraction_of_exp10": target_frac,
            "calibrated_weight_step24000": w24,
            "calibrated_weight_step0": w0,
            "geometric_mean_weight": float(math.sqrt(max(w24 * w0, 0.0))),
        }

    inact_frac = stage1["arms"]["raw"]["pooled_side_partition"]["inactive_side_error_fraction"]
    return {
        "tta_and_blend_routing": tta_decisions,
        "inactive_side_error_share_at_45dbfs": float(inact_frac),
        "silent_frame_penalty_recommended": bool(inact_frac >= 0.05),
        "calibrated_candidate_weights": {
            "asym_leak": _cal("asym_leak", 0.15),
            "inact_l2_55": _cal("inact_l2_55", 0.10),
            "inact_l2_80": _cal("inact_l2_80", 0.10),
            "reflect_mr_ms_logmag": _cal("reflect_mr_ms_logmag", 0.25),
        },
        "generalization_gap_raw_vocal_sdr_db": float(
            stage2["train_panel"]["raw"]["artist_macro"]["vocal_sdr_db"] - raw_dev["vocal_sdr_db"]
        ),
    }


def _render_markdown_report(results: dict) -> str:
    lines = [
        "# EXP15 Forensic Diagnostic, Zero-Training TTA & Gradient Calibration Report",
        "",
        f"Generated UTC: `{results['timestamp_utc']}`",
        f"Checkpoint SHA-256: `{results['seal']['checkpoint_sha256']}` (step {results['config']['checkpoint_step']})",
        "",
        "## Stage 1: Frozen Development Panel (16 songs, 7 artists)",
        "",
        "| Arm | Vocal SDR (dB) | Vocal SI-SDR (dB) | Inst SDR (dB) | V-Side SDR (dB) | Active-Only V-Side (dB) | I-Side SDR (dB) | Abs Bleed (%) | Inactive Side Err (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, arm_data in results["stage1_development"]["arms"].items():
        m = arm_data["artist_macro"]
        lines.append(
            f"| {arm_name} | {m['vocal_sdr_db']:.4f} | {m['vocal_si_sdr_db']:.4f} | "
            f"{m['instrumental_sdr_db']:.4f} | {m['v_side_sdr_db']:.4f} | "
            f"{m['active_only_v_side_sdr_db']:.4f} | {m['i_side_sdr_db']:.4f} | "
            f"{100.0 * m['abs_vocal_bleed_coeff']:.4f} | {100.0 * m['inactive_side_error_fraction']:.2f} |"
        )

    lines.extend([
        "",
        "### Exact 7-Artist Permutation Deltas vs Raw",
        "",
        "| Comparison Arm | Vocal SDR Δ | exact p | Artists Improved | V-Side Δ | Active V-Side Δ | Abs Bleed Δ (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm_name, cmp_data in results["stage1_development"]["comparisons_vs_raw"].items():
        v = cmp_data["vocal_sdr_db"]
        vs = cmp_data["v_side_sdr_db"]
        avs = cmp_data["active_only_v_side_sdr_db"]
        bl = cmp_data["abs_vocal_bleed_coeff"]
        lines.append(
            f"| {arm_name} | {v['mean_delta']:+.4f} | {v['exact_p_two_sided']:.6f} | "
            f"{v['artists_improved']}/7 | {vs['mean_delta']:+.4f} | {avs['mean_delta']:+.4f} | {100.0 * bl['mean_delta']:+.4f} |"
        )

    s2 = results["stage2_train_and_manifest"]
    raw_tp = s2["train_panel"]["raw"]
    ema_tp = s2["train_panel"]["ema"]
    lines.extend([
        "",
        "## Stage 2: Train Panel Generalization & 60-Song Sampling Manifest",
        "",
        f"- 16-artist train panel Raw Vocal SDR: `{raw_tp['artist_macro']['vocal_sdr_db']:.4f} dB` "
        f"(generalization gap vs dev: `{results['exp18_calibration']['generalization_gap_raw_vocal_sdr_db']:+.4f} dB`)",
        f"- 60-song train inactive 1s frame fractions: `-45 dBFS={100.0 * s2['manifest']['inactive_fractions']['-45.0']:.2f}%`, "
        f"`-55 dBFS={100.0 * s2['manifest']['inactive_fractions']['-55.0']:.2f}%`, "
        f"`-80 dBFS={100.0 * s2['manifest']['inactive_fractions']['-80.0']:.2f}%`",
        f"- cIRM audit (16 crops): median |M_ideal| p95=`{s2['cirm_audit']['median_ideal_p95']:.3f}`, "
        f"p99=`{s2['cirm_audit']['median_ideal_p99']:.3f}`, cap-2 vs cap-4 oracle SDR loss=`{s2['cirm_audit']['mean_oracle_cap2_vs_cap4_sdr_loss_db']:.4f} dB`",
        f"- Boundary RMSE ratio (edge 1024 / interior): `{s2['boundary_and_scale_audit']['mean_edge_to_interior_rmse_ratio']:.4f}`",
        "",
        "### Stage 2 Train Panel Artist-Macro Metrics & Missing-Metric Accounting",
        "",
        "| Metric | Raw Macro | EMA Macro | valid_artist_counts (Raw / EMA) | missing_metric_artists (Raw / EMA) |",
        "|---|---:|---:|---:|---|",
    ])
    for metric_key in METRICS:
        raw_val = raw_tp["artist_macro"].get(metric_key)
        ema_val = ema_tp["artist_macro"].get(metric_key)
        raw_val_str = f"{raw_val:.4f}" if raw_val is not None else "N/A"
        ema_val_str = f"{ema_val:.4f}" if ema_val is not None else "N/A"
        raw_cnt = raw_tp.get("valid_artist_counts", {}).get(metric_key, 0)
        ema_cnt = ema_tp.get("valid_artist_counts", {}).get(metric_key, 0)
        raw_miss = raw_tp.get("missing_metric_artists", {}).get(metric_key, [])
        ema_miss = ema_tp.get("missing_metric_artists", {}).get(metric_key, [])
        raw_miss_str = ", ".join(raw_miss) if raw_miss else "none"
        ema_miss_str = ", ".join(ema_miss) if ema_miss else "none"
        lines.append(
            f"| {metric_key} | {raw_val_str} | {ema_val_str} | {raw_cnt} / {ema_cnt} | {raw_miss_str} / {ema_miss_str} |"
        )
    lines.extend([
        "",
        "## Stage 3: Gradient Calibration Summary (24 Stratified Batches)",
        "",
        "| Term | Step 24k Param L2 | Step 0 Param L2 | Step 24k Output L2 | Calibrated Weight (GeoMean) |",
        "|---|---:|---:|---:|---:|",
    ])
    p24 = results["stage3_gradients"]["raw_step24000"]["overall"]
    p0 = results["stage3_gradients"]["seed909_step0"]["overall"]
    cal = results["exp18_calibration"]["calibrated_candidate_weights"]
    for t in ALL_PROBE_TERM_NAMES:
        w_str = f"{cal[t]['geometric_mean_weight']:.6f}" if t in cal else "-"
        lines.append(
            f"| {t} | {p24['median_param_grad_l2'][t]:.6f} | {p0['median_param_grad_l2'][t]:.6f} | "
            f"{p24['median_output_grad_l2'][t]:.6f} | {w_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_full_diagnostics(cfg: dict, resume: bool = False) -> dict:
    started = perf_counter()
    seal_info = seal_verify(cfg)
    runtime_info = configure_deterministic_runtime(cfg["seed"])
    device = torch.device("cuda", runtime_info["device_index"])
    roster = load_exp10_roster()
    ckpt_state, ckpt_digests = load_frozen_checkpoint(cfg)
    archive_path = resolve_moisesdb_archive(cfg, roster)

    history = read_json(ARCHIVED_HISTORY_PATH)
    step24k = history[-1]
    if step24k["step"] != cfg["checkpoint_step"]:
        raise ValueError("Expected step 24000 in validation_history.json")

    ckpt_sha = ckpt_digests["checkpoint_sha256"]
    cfg_sha = _config_sha256(cfg)
    loaded_from_cache: list[str] = []

    model_raw = Separator(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    model_raw.load_state_dict(ckpt_state["raw_model"], strict=True)
    model_ema = Separator(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    model_ema.load_state_dict(ckpt_state["ema"]["weights"], strict=True)

    # Stage 1: Full 16-song development panel across 5 arms
    s1_cached = _load_stage_cache(STAGE1_CACHE_PATH, "stage1", ckpt_sha, cfg_sha) if resume else None
    if s1_cached is not None and "stage1_out" in s1_cached:
        stage1_out = s1_cached["stage1_out"]
        loaded_from_cache.append("stage1")
        print(f"Stage 1: loaded from verified cache {STAGE1_CACHE_PATH.name}", flush=True)
    else:
        print("Stage 1: evaluating 16 frozen development songs across 5 arms...", flush=True)
        development = roster["development"]
        thresholds = tuple(float(t) for t in cfg["inactive_thresholds_dbfs"])
        arm_names = ("raw", "ema", "blend_raw_ema_0p5", "raw_channel_swap_tta", "raw_polarity_flip_tta")
        arm_rows: dict[str, list[dict]] = {name: [] for name in arm_names}
        arm_profiles: dict[str, list[dict]] = {name: [] for name in arm_names}
        parity_max = {"raw": 0.0, "ema": 0.0}

        for idx, key in enumerate(development.keys()):
            with open_references(development, key) as refs:
                vocals, inst = (np.ascontiguousarray(r.T) for r in refs)
            mix = vocals + inst
            artist_key = development[key]["artist_key"]

            pv_raw, pi_raw, perf_raw = predict_song_2s(model_raw, mix, device, hop_seconds=cfg["hop_seconds"])
            pv_ema, pi_ema, perf_ema = predict_song_2s(model_ema, mix, device, hop_seconds=cfg["hop_seconds"])
            pv_blend, pi_blend = blend_predictions(mix, pv_raw, pv_ema, alpha=cfg["blend_alpha"])
            pv_swap, pi_swap, perf_swap = predict_channel_swap_tta(model_raw, mix, device, pred_v_base=pv_raw, hop_seconds=cfg["hop_seconds"])
            pv_pol, pi_pol, perf_pol = predict_polarity_flip_tta(model_raw, mix, device, pred_v_base=pv_raw, hop_seconds=cfg["hop_seconds"])

            arm_preds = {
                "raw": (pv_raw, pi_raw, perf_raw),
                "ema": (pv_ema, pi_ema, perf_ema),
                "blend_raw_ema_0p5": (pv_blend, pi_blend, {"chunks": perf_raw["chunks"] + perf_ema["chunks"], "inference_seconds": perf_raw["inference_seconds"] + perf_ema["inference_seconds"]}),
                "raw_channel_swap_tta": (pv_swap, pi_swap, perf_swap),
                "raw_polarity_flip_tta": (pv_pol, pi_pol, perf_pol),
            }
            for arm_name, (pv, pi, perf) in arm_preds.items():
                sm = song_metrics(mix, vocals, inst, pv, pi)
                if arm_name in ("raw", "ema"):
                    archived_row = step24k["validation"][arm_name]["songs"][idx]
                    row_check = {"uuid": key, "artist_key": artist_key, "chunks": perf["chunks"], **sm}
                    deltas = _check_parity_row(row_check, archived_row, cfg["parity_atol"], arm_name, key)
                    parity_max[arm_name] = max(parity_max[arm_name], max(deltas.values()))
                ext = extended_song_diagnostics(mix, vocals, inst, pv, pi, thresholds_dbfs=thresholds)
                prof = band62_and_stereo_profile(mix, vocals, pv, device=device)
                row_full = {
                    "uuid": key,
                    "artist_key": artist_key,
                    "chunks": int(perf["chunks"]),
                    "inference_seconds": float(perf["inference_seconds"]),
                    **sm,
                    **ext,
                    "active_only_v_side_sdr_db": ext["active_inactive_side"]["active_only_v_side_sdr_db"],
                    "full_v_side_sdr_db": ext["active_inactive_side"]["full_v_side_sdr_db"],
                    "inactive_side_error_fraction": ext["active_inactive_side"]["inactive_side_error_fraction"],
                    "inactive_pred_side_rms": ext["active_inactive_side"]["inactive_pred_side_rms"],
                    "active_sample_fraction": ext["active_inactive_side"]["active_sample_fraction"],
                    "dead_zone_pos_0_to_0p05_fraction": ext["pj_histogram"]["dead_zone_pos_0_to_0p05_fraction"],
                    "dead_zone_pos_0_to_0p05_energy_share": ext["pj_histogram"]["dead_zone_pos_0_to_0p05_energy_share"],
                }
                _assert_all_finite_song_row(row_full, f"dev:{arm_name}:{key}")
                arm_rows[arm_name].append(row_full)
                arm_profiles[arm_name].append(prof)
            del vocals, inst, mix, pv_raw, pi_raw, pv_ema, pi_ema, pv_blend, pi_blend, pv_swap, pi_swap, pv_pol, pi_pol
            print(f"  Stage 1 song {idx + 1}/16 {key} complete", flush=True)

        arms_summary = {name: _aggregate_arm_summary(arm_rows[name], arm_profiles[name]) for name in arm_names}
        comparisons_vs_raw = {}
        perm_metrics = (
            ("vocal_sdr_db", True),
            ("vocal_si_sdr_db", True),
            ("instrumental_sdr_db", True),
            ("v_side_sdr_db", True),
            ("active_only_v_side_sdr_db", True),
            ("i_side_sdr_db", True),
            ("abs_vocal_bleed_coeff", False),
            ("signed_vocal_bleed_coeff", False),
        )
        raw_artists = arms_summary["raw"]["per_artist"]
        for arm_name in arm_names[1:]:
            cand_artists = arms_summary[arm_name]["per_artist"]
            comparisons_vs_raw[arm_name] = {
                metric_key: exact_artist_permutation_test(
                    {a: cand_artists[a][metric_key] - raw_artists[a][metric_key] for a in sorted(raw_artists)},
                    higher_is_better=higher,
                )
                for metric_key, higher in perm_metrics
            }

        stage1_out = {
            "parity_max_abs_delta": parity_max,
            "arms": arms_summary,
            "comparisons_vs_raw": comparisons_vs_raw,
        }
        _check_memory_guard(device, cfg["memory_guard_gib"], "stage1")
        _save_stage_cache(STAGE1_CACHE_PATH, "stage1", ckpt_sha, cfg_sha, {"stage1_out": stage1_out})
        print(f"  Stage 1 cache flushed to {STAGE1_CACHE_PATH.name}", flush=True)

    # Stage 2: Train panel + 60-song manifest
    s2_cached = _load_stage_cache(STAGE2_CACHE_PATH, "stage2", ckpt_sha, cfg_sha) if resume else None
    stage2_recomputed = False
    if s2_cached is not None and "stage2_out" in s2_cached and "crops_by_stratum" in s2_cached:
        stage2_full = s2_cached["stage2_out"]
        crops_by_stratum = s2_cached["crops_by_stratum"]
        loaded_from_cache.append("stage2")
        print(f"Stage 2: loaded from verified cache {STAGE2_CACHE_PATH.name}", flush=True)
    else:
        stage2_recomputed = True
        stage2_full = _select_train_panel_and_stream_manifest(archive_path, roster, cfg, model_raw, model_ema, device)
        crops_by_stratum = stage2_full.pop("crops_by_stratum")
        _check_memory_guard(device, cfg["memory_guard_gib"], "stage2")
        _save_stage_cache(
            STAGE2_CACHE_PATH,
            "stage2",
            ckpt_sha,
            cfg_sha,
            {"stage2_out": stage2_full, "crops_by_stratum": crops_by_stratum},
        )
        print(f"  Stage 2 cache flushed to {STAGE2_CACHE_PATH.name}", flush=True)

    # Stage 3: Stratified 24-batch gradient probe on Raw step 24,000 and seed 909 step 0
    s3_cached = _load_stage_cache(STAGE3_CACHE_PATH, "stage3", ckpt_sha, cfg_sha) if (resume and not stage2_recomputed) else None
    if s3_cached is not None and "stage3_out" in s3_cached:
        stage3_out = s3_cached["stage3_out"]
        loaded_from_cache.append("stage3")
        print(f"Stage 3: loaded from verified cache {STAGE3_CACHE_PATH.name}", flush=True)
    else:
        print("Stage 3: staging 24 stratified batches for Raw step 24,000 & Step 0 gradient probes...", flush=True)
        batches_by_stratum = _stage_stratified_batches(archive_path, roster, crops_by_stratum, cfg)
        model_step0 = build_fresh_step0_model(cfg["seed"], cfg["expected_initial_model_sha256"]).to(device).eval().requires_grad_(False)

        stage3_out = {}
        for model_label, mdl in (("raw_step24000", model_raw), ("seed909_step0", model_step0)):
            stratum_probes: dict[str, list[dict]] = {}
            all_probes: list[dict] = []
            for stratum in ("silent_quiet", "low_snr", "mid_high_snr"):
                probes_list = []
                for batch_meta, x_cpu, v_cpu in batches_by_stratum[stratum]:
                    x_dev = x_cpu.to(device=device, dtype=torch.float32)
                    v_dev = v_cpu.to(device=device, dtype=torch.float32)
                    res = measure_batch_gradients(mdl, x_dev, v_dev, resolutions=tuple(cfg["mr_stft_resolutions"]))
                    res["batch_meta"] = batch_meta
                    probes_list.append(res)
                    all_probes.append(res)
                    del x_dev, v_dev
                    _check_memory_guard(device, cfg["memory_guard_gib"], f"stage3:{model_label}:{stratum}")
                stratum_probes[stratum] = probes_list
            stage3_out[model_label] = {
                "overall": _aggregate_gradient_probes(all_probes),
                "by_stratum": {s: _aggregate_gradient_probes(lst) for s, lst in stratum_probes.items()},
            }
            print(f"  Stage 3 probes complete for {model_label}", flush=True)
        _save_stage_cache(STAGE3_CACHE_PATH, "stage3", ckpt_sha, cfg_sha, {"stage3_out": stage3_out})
        print(f"  Stage 3 cache flushed to {STAGE3_CACHE_PATH.name}", flush=True)

    calibration = _derive_calibrated_exp18_design(stage1_out, stage2_full, stage3_out)
    mem_final = _check_memory_guard(device, cfg["memory_guard_gib"], "final")
    untouched = verify_untouched()

    results = {
        "mode": "full_diagnostics",
        "timestamp_utc": utc_now(),
        "config": cfg,
        "seal": seal_info,
        "checkpoint_digests": ckpt_digests,
        "runtime": runtime_info,
        "cache_resume": {
            "resume_enabled": bool(resume),
            "checkpoint_sha256": ckpt_sha,
            "config_sha256": cfg_sha,
            "stages_loaded_from_cache": loaded_from_cache,
        },
        "stage1_development": stage1_out,
        "stage2_train_and_manifest": stage2_full,
        "stage3_gradients": stage3_out,
        "exp18_calibration": calibration,
        "measured_full_run_resources": {
            "total_seconds": float(perf_counter() - started),
            "cuda_memory": mem_final,
        },
        "untouched_verification": untouched,
    }

    _write_json_strict(SEAL_EXP15_DIR / "EXP15_RESULTS.json", results)
    (SEAL_EXP15_DIR / "EXP15_REPORT.md").write_text(_render_markdown_report(results), encoding="utf-8")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true", help="Run read-only preflight seal, parity, and 1-batch probe checks.")
    group.add_argument(
        "--authorize-full-diagnostics",
        action="store_true",
        help="Run full Stages 0-3 Exp15 forensic diagnostics (requires explicit user authorization).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume --authorize-full-diagnostics from verified per-stage cache files if present.",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    if args.resume and not args.authorize_full_diagnostics:
        parser.error("--resume requires --authorize-full-diagnostics")
    cfg = load_config()
    if args.preflight:
        report = run_preflight(cfg)
        print(
            f"PREFLIGHT PASS: Raw song0 max delta={report['song0_parity']['raw']['max_abs_parity_delta']:.2e}, "
            f"EMA song0 max delta={report['song0_parity']['ema']['max_abs_parity_delta']:.2e}, "
            f"Mask recon max delta={report['mask_extraction_check']['reconstruction_max_abs_error']:.2e}, "
            f"Peak reserved VRAM={report['measured_preflight_resources']['cuda_memory']['peak_reserved_gib']:.3f} GiB, "
            f"Elapsed={report['measured_preflight_resources']['total_preflight_seconds']:.2f} s",
            flush=True,
        )
    else:
        results = run_full_diagnostics(cfg, resume=args.resume)
        print(
            f"EXP15 FULL DIAGNOSTICS PASS: elapsed={results['measured_full_run_resources']['total_seconds']:.2f} s, "
            f"peak VRAM={results['measured_full_run_resources']['cuda_memory']['peak_reserved_gib']:.3f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
