"""Unit and GPU integration tests for Exp22 (SeparatorExp22, loss_exp22, data_exp22, scheduler, resume, pilot report)."""
import sys

sys.dont_write_bytecode = True

from collections import Counter
import math
from pathlib import Path
import random
from tempfile import mkdtemp
import unittest

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

TESTS_DIR = Path(__file__).resolve().parent
EXP22_DIR = TESTS_DIR.parent
REPO_ROOT = EXP22_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cache_exp21 import write_song_npy_atomic
from checkpoint import write_json
from data_exp22 import (
    DEFAULT_RMS_HOP_FRAMES,
    Exp22DataLoader,
    apply_vocal_eq_aug,
    apply_vocal_saturation_aug,
    apply_vocal_stereo_aug_exp22,
    augment_pure_instrumental_exp22,
    augment_stems_exp22,
    compute_song_index_entry_exp21,
    constant_power_pan_gains,
    rmtree_force,
    verify_train_cache_exp21,
)
from loss_exp22 import EXP22_LOSS_WEIGHTS, LOSS_TERM_NAMES_EXP22, exp22_loss
from model_exp22 import (
    BASE_WIDTH,
    EXPECTED_PARAMETERS,
    HEAD_DIM,
    HEADS,
    MASK_CAP,
    NUM_BLOCKS,
    PAIRS,
    WIDTH,
    SeparatorExp22,
)
from scratch_model import RATE, SEGMENT, seed_all
from scratch_train import model_digest
from train_exp22 import (
    BACKENDS,
    SUNNYSIDEUP_SPARSE_UUID,
    Exp22CheckpointStore,
    Experiment22,
    artist_macro_exp22,
    bind,
    build_optimizer_exp22,
    build_warmup_cosine_scheduler,
    ema_digest,
    generate_pilot_report,
    provenance,
    setup_deterministic_cuda,
    should_validate_step,
    write_live_progress_report,
)


def _build_synthetic_cache(root: Path, cfg_data: dict) -> tuple[Path, dict]:
    cache_dir = root / "synth_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = SEGMENT * 2
    t = np.arange(frames, dtype=np.float64) / RATE
    hop = int(cfg_data.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))

    specs = [
        ("song-strict-a1", "artist-a", "moisesdb_strict", "normal"),
        ("song-tail-b1", "artist-b", "moisesdb_silent_tail", "stereo"),
        ("song-bleed-c1", "artist-c", "moisesdb_inst_bleed", "hot"),
        ("song-musdb-a2", "artist-a", "musdb18hq_train", "quiet"),
        ("musdb18hq_zero_vocal", "artist-z", "musdb18hq_train", "zero_vocal"),
    ]
    songs_index = {}
    for idx, (uuid, artist, src, kind) in enumerate(specs):
        base_v = 0.08 * np.sin(2.0 * np.pi * (220.0 + 30 * idx) * t)
        base_i = 0.12 * np.cos(2.0 * np.pi * (110.0 + 15 * idx) * t)
        if kind == "zero_vocal":
            vocal_lr = np.zeros((2, frames), dtype=np.float32)
            inst_lr = np.stack([base_i, 0.9 * base_i], axis=0).astype(np.float32)
        elif kind == "stereo":
            v_l = base_v + 0.03 * np.sin(2.0 * np.pi * 330.0 * t)
            v_r = base_v - 0.03 * np.sin(2.0 * np.pi * 330.0 * t)
            vocal_lr = np.stack([v_l, v_r], axis=0).astype(np.float32)
            inst_lr = np.stack([base_i, 0.9 * base_i], axis=0).astype(np.float32)
        elif kind == "hot":
            hot_v = 0.95 * np.sin(2.0 * np.pi * 260.0 * t)
            hot_i = 0.95 * np.sin(2.0 * np.pi * 173.0 * t)
            vocal_lr = np.stack([hot_v, 0.7 * hot_v], axis=0).astype(np.float32)
            inst_lr = np.stack([hot_i, 0.8 * hot_i], axis=0).astype(np.float32)
        elif kind == "quiet":
            q_v = 0.002 * np.sin(2.0 * np.pi * 200.0 * t)
            q_v[frames // 2 :] *= 3.0
            vocal_lr = np.stack([q_v, q_v], axis=0).astype(np.float32)
            inst_lr = np.stack([base_i, base_i], axis=0).astype(np.float32)
        else:
            vocal_lr = np.stack([base_v, base_v], axis=0).astype(np.float32)
            inst_lr = np.stack([base_i, 0.8 * base_i], axis=0).astype(np.float32)

        npy_path = cache_dir / f"{uuid}.npy"
        write_song_npy_atomic(npy_path, vocal_lr, inst_lr)
        songs_index[uuid] = compute_song_index_entry_exp21(
            npy_path,
            uuid,
            artist,
            frames,
            src,
            rms_hop_frames=hop,
            segment_frames=SEGMENT,
            vocal_active_rms_threshold=float(cfg_data.get("vocal_active_rms_threshold", 0.01)),
        )

    write_json(
        cache_dir / "cache_index.json",
        {
            "schema": 1,
            "sample_rate": RATE,
            "segment_frames": SEGMENT,
            "rms_hop_frames": hop,
            "num_songs": len(songs_index),
            "num_artists": len({v["artist_key"] for v in songs_index.values()}),
            "total_frames": sum(int(v["num_frames"]) for v in songs_index.values()),
            "total_bytes": sum(int(v["bytes"]) for v in songs_index.values()),
            "songs": songs_index,
        },
    )
    verified = verify_train_cache_exp21(cache_dir, rms_hop_frames=hop, segment_frames=SEGMENT)
    return cache_dir, verified


class TestExp22(unittest.TestCase):
    def test_01_model_architecture_params_init_and_equivariance(self):
        cfg, _ = bind()
        self.assertEqual(WIDTH, 384)
        self.assertEqual(HEADS, 8)
        self.assertEqual(HEAD_DIM, 48)
        self.assertEqual(PAIRS, 8)
        self.assertEqual(NUM_BLOCKS, 16)

        seed_all(909, deterministic=True)
        model = SeparatorExp22(checkpoint_blocks=True).eval()
        seed_all(909, deterministic=True)
        model_nockpt = SeparatorExp22(checkpoint_blocks=False).eval()

        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 31_716_740)
        self.assertEqual(n_params, EXPECTED_PARAMETERS)
        self.assertEqual(model_digest(model), cfg["expected_initial_model_sha256"])
        self.assertEqual(model_digest(model), model_digest(model_nockpt))
        self.assertEqual([b.axis for b in model.blocks], ["time", "band"] * 8)

        # Depth- and width-scaled init std checks
        width_scale = math.sqrt(BASE_WIDTH / WIDTH)
        self.assertAlmostEqual(float(model.project[-1].weight.std()), 0.02 * width_scale, delta=0.002)
        self.assertAlmostEqual(float(model.mask_features[1].weight.std()), 0.02 * width_scale, delta=0.002)
        self.assertAlmostEqual(float(model.readout[-1].weight.std()), 0.006 * width_scale, delta=0.001)
        expected_res_std = 0.02 / math.sqrt(2.0 * len(model.blocks))
        self.assertAlmostEqual(float(model.blocks[0].attn_out.weight.std()), expected_res_std, delta=0.001)
        self.assertAlmostEqual(float(model.blocks[0].ff[2].weight.std()), expected_res_std, delta=0.001)

        # RMS equivariance, mixture consistency, radial mask cap < 4.0, silence safety, and group_chunk parity
        g_cpu = torch.Generator().manual_seed(42)
        x = 0.06 * torch.randn(1, 2, 16384, generator=g_cpu)
        with torch.inference_mode():
            v1, i1, mask1 = model(x, return_mask=True)
            self.assertLess(float((v1 + i1 - x).abs().max().item()), 1e-6)
            self.assertLess(float(mask1.abs().max().item()), MASK_CAP)

            for gain in (0.1, 0.5, 2.5):
                vg, ig = model(gain * x)
                rel_err = float((vg - gain * v1).abs().max() / v1.abs().max().clamp_min(1e-6))
                self.assertLess(rel_err, 1e-5)
                self.assertLess(float((vg + ig - gain * x).abs().max().item()), 1e-6)

            v_zero, i_zero = model(torch.zeros_like(x))
            self.assertTrue(torch.isfinite(v_zero).all().item() and torch.isfinite(i_zero).all().item())
            self.assertEqual(float(v_zero.abs().max().item()), 0.0)
            self.assertEqual(float(i_zero.abs().max().item()), 0.0)

            model_gc = SeparatorExp22(checkpoint_blocks=False, group_chunk=64).eval()
            model_gc.load_state_dict(model.state_dict(), strict=True)
            v_gc, i_gc = model_gc(x)
            self.assertLess(float((v_gc - v1).abs().max().item()), 1e-6)
            self.assertLess(float((i_gc - i1).abs().max().item()), 1e-6)

    def test_02_loss_exp22_asymmetry_inst_logmag_and_bf16_gradients(self):
        # 1. CPU functional checks: directional asymmetry & inst_logmag_l1 sensitivity
        t = torch.arange(RATE, dtype=torch.float32) / RATE
        v = 0.08 * torch.sin(2.0 * math.pi * 440.0 * t)[None, None].repeat(2, 2, 1)
        i = 0.12 * torch.cos(2.0 * math.pi * 110.0 * t)[None, None].repeat(2, 2, 1)
        mix = v + i

        est_under = 0.85 * v  # pred_i = i + 0.15*v -> positive projection (+0.15)
        est_over = 1.15 * v   # pred_i = i - 0.15*v -> negative projection (-0.15)
        terms_under = exp22_loss(None, mix, est_under, v)
        terms_over = exp22_loss(None, mix, est_over, v)

        self.assertGreater(float(terms_under["asym_bleed"].item()), 0.0)
        self.assertEqual(float(terms_over["asym_bleed"].item()), 0.0)
        self.assertGreater(float(terms_under["inst_logmag_l1"].item()), 0.0)

        # Adding faint vocal harmonics inside pred_i increases inst_logmag_l1
        terms_exact = exp22_loss(None, mix, v, v)
        self.assertAlmostEqual(float(terms_exact["inst_logmag_l1"].item()), 0.0, places=6)
        self.assertGreater(float(terms_under["inst_logmag_l1"].item()), float(terms_exact["inst_logmag_l1"].item()))

        # 2. CUDA BF16 + FP32 gradient flow through every individual term + pure-inst safety
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA BF16 required for SeparatorExp22 gradient audit")
        setup_deterministic_cuda(909)
        device = torch.device("cuda")

        g = torch.Generator(device=device).manual_seed(1234)
        inst = 0.10 * torch.randn(2, 2, SEGMENT, device=device, generator=g)
        voc = 0.08 * torch.randn(2, 2, SEGMENT, device=device, generator=g)
        mix_mixed = voc + inst
        mix_zero = inst.clone()
        voc_zero = torch.zeros_like(voc)

        seed_all(909, deterministic=True)
        model = SeparatorExp22(checkpoint_blocks=True).to(device)
        for term_name in LOSS_TERM_NAMES_EXP22:
            model.zero_grad(set_to_none=True)
            with sdpa_kernel(BACKENDS), torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                est, _ = model(mix_mixed)
            terms = exp22_loss(model, mix_mixed, est, voc)
            val = terms[term_name]
            self.assertTrue(torch.isfinite(val).item(), msg=f"Non-finite {term_name}")
            self.assertGreater(float(val.item()), 0.0, msg=f"Expected positive {term_name} on random init")
            val.backward()
            grad_norm_sq = sum(float(p.grad.detach().float().square().sum().item()) for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm_sq, 0.0, msg=f"Zero gradient for loss term {term_name}")
            for pname, p in model.named_parameters():
                self.assertIsNotNone(p.grad, msg=f"Missing grad for {pname} under {term_name}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), msg=f"Non-finite grad for {pname} under {term_name}")

        # Pure-instrumental batch (vocals == 0) must yield finite total loss and finite grads
        for use_bf16 in (False, True):
            model.zero_grad(set_to_none=True)
            with sdpa_kernel(BACKENDS), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                est_z, _ = model(mix_zero)
            terms_z = exp22_loss(model, mix_zero, est_z, voc_zero)
            loss_z = sum(EXP22_LOSS_WEIGHTS[k] * terms_z[k] for k in EXP22_LOSS_WEIGHTS)
            self.assertTrue(torch.isfinite(loss_z).item())
            loss_z.backward()
            for pname, p in model.named_parameters():
                self.assertTrue(torch.isfinite(p.grad).all().item(), msg=f"Non-finite zero-vocal grad for {pname}")

    def test_03_warmup_cosine_scheduler_36k(self):
        cfg, _ = bind()
        model = torch.nn.Linear(4, 4)
        opt = build_optimizer_exp22(model, lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
        sched = build_warmup_cosine_scheduler(
            opt,
            lr=cfg["optimizer"]["lr"],
            warmup_steps=cfg["scheduler"]["warmup_steps"],
            total_steps=cfg["scheduler"]["T_max"],
            start_lr=cfg["scheduler"]["start_lr"],
            eta_min=cfg["scheduler"]["eta_min"],
        )
        lrs = {}
        for step in range(36001):
            if step in (0, 500, 1000, 5999, 6000, 6001, 36000):
                lrs[step] = opt.param_groups[0]["lr"]
            if step < 36000:
                opt.step()
                sched.step()

        self.assertAlmostEqual(lrs[0], 1.8e-5, places=11)
        self.assertAlmostEqual(lrs[500], 9.9e-5, places=11)
        self.assertAlmostEqual(lrs[1000], 1.8e-4, places=11)
        self.assertGreater(lrs[5999], lrs[6000])
        self.assertGreater(lrs[6000], lrs[6001])
        self.assertAlmostEqual(lrs[36000], 1.8e-5, places=11)

    def test_04_data_exp22_snr_widening_timbre_augs_and_linearity(self):
        cfg, _ = bind()
        cfg_data = dict(cfg["data_exp22"])

        g_l, g_r = constant_power_pan_gains(2.0)
        self.assertAlmostEqual(0.5 * (g_l * g_l + g_r * g_r), 1.0, places=6)

        t = np.arange(RATE, dtype=np.float32) / RATE
        mono = 0.08 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        stereo_v = np.stack([mono, mono], axis=0).astype(np.float32)
        inst_s = np.stack([0.12 * np.cos(2.0 * np.pi * 110.0 * t), 0.10 * np.cos(2.0 * np.pi * 110.0 * t)], axis=0).astype(np.float32)

        v_eq, eq_meta = apply_vocal_eq_aug(stereo_v, random.Random(11), {**cfg_data, "vocal_eq_prob": 1.0})
        self.assertTrue(eq_meta["vocal_eq_applied"])
        self.assertLessEqual(eq_meta["vocal_eq_max_abs_db"], 6.0 + 1e-6)
        self.assertEqual(v_eq.shape, stereo_v.shape)

        v_sat, sat_meta = apply_vocal_saturation_aug(stereo_v, random.Random(12), {**cfg_data, "vocal_sat_prob": 1.0})
        self.assertTrue(sat_meta["vocal_sat_applied"])
        self.assertGreaterEqual(sat_meta["vocal_sat_wet"], 0.10)
        self.assertLessEqual(sat_meta["vocal_sat_wet"], 0.25)

        v_st, st_meta = apply_vocal_stereo_aug_exp22(
            stereo_v, random.Random(13), {**cfg_data, "vocal_chorus_widen_prob": 1.0}
        )
        self.assertTrue(st_meta["vocal_chorus_widened"])
        self.assertGreater(st_meta["vocal_chorus_delay_samples"], 0)

        mix_s, v_s, i_s, meta_s = augment_stems_exp22(
            stereo_v,
            inst_s,
            is_cross_mix=True,
            rng=random.Random(17),
            cfg_aug={**cfg_data, "vocal_eq_prob": 1.0, "vocal_sat_prob": 1.0},
        )
        self.assertTrue(meta_s["vocal_eq_applied"] and meta_s["vocal_sat_applied"])
        self.assertLess(float(np.max(np.abs(mix_s - (v_s + i_s)))), 1e-6)

        hot = np.stack([10.0 * mono, -10.0 * mono], axis=0).astype(np.float32)
        mix_pi, voc_pi, inst_pi, meta_pi = augment_pure_instrumental_exp22(hot, random.Random(3), cfg_data)
        self.assertEqual(float(np.max(np.abs(voc_pi))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(mix_pi))), 0.99 + 1e-6)
        self.assertTrue(np.array_equal(mix_pi, inst_pi))
        self.assertFalse(meta_pi["vocal_eq_applied"])

        # Sampling distribution & determinism over 4,000 draws
        tmp = Path(mkdtemp(prefix="exp22_test_dist_"))
        try:
            cache_dir = tmp / "dist_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            hop = 512
            seg = 2048
            frames = hop * 40
            specs = [
                ("s-a1", "artist-a", "moisesdb_strict", True),
                ("s-b1", "artist-b", "musdb18hq_train", True),
                ("s-z0", "artist-z", "musdb18hq_train", False),
            ]
            t_s = np.arange(frames, dtype=np.float64) / RATE
            songs_idx = {}
            for idx, (uuid, artist, src, has_v) in enumerate(specs):
                v_wave = np.zeros(frames, dtype=np.float64)
                if has_v:
                    v_wave[frames // 2 :] = 0.08 * np.sin(2.0 * np.pi * (220.0 + 20 * idx) * t_s[frames // 2 :])
                i_wave = 0.10 * np.cos(2.0 * np.pi * (110.0 + 10 * idx) * t_s)
                npy_path = cache_dir / f"{uuid}.npy"
                write_song_npy_atomic(
                    npy_path,
                    np.stack([v_wave, v_wave], axis=0).astype(np.float32),
                    np.stack([i_wave, 0.9 * i_wave], axis=0).astype(np.float32),
                )
                songs_idx[uuid] = compute_song_index_entry_exp21(
                    npy_path, uuid, artist, frames, src, rms_hop_frames=hop, segment_frames=seg, vocal_active_rms_threshold=0.01
                )

            mode_counts: Counter[str] = Counter()
            zero_vocal_cross_donor = 0
            max_lin_err = 0.0
            with Exp22DataLoader(cache_dir, {"songs": songs_idx}, seed=909, cfg_data=cfg_data, batch_size=4, segment=seg) as loader:
                for step in range(1000):
                    for item_idx in range(4):
                        mix, voc, inst, meta = loader.sample_item(step, item_idx)
                        mode_counts[meta["sample_mode"]] += 1
                        max_lin_err = max(max_lin_err, float(np.max(np.abs(mix - (voc + inst)))))
                        if meta["sample_mode"] == "cross_mix" and meta["vocal_uuid"] == "s-z0":
                            zero_vocal_cross_donor += 1
                m1, v1, i1, meta1 = loader.sample_item(37, 2)

            with Exp22DataLoader(cache_dir, {"songs": songs_idx}, seed=909, cfg_data=cfg_data, batch_size=4, segment=seg) as loader2:
                _ = loader2.sample_item(999, 3)
                m2, v2, i2, meta2 = loader2.sample_item(37, 2)
                self.assertTrue(np.array_equal(m1, m2))
                self.assertTrue(np.array_equal(v1, v2))
                self.assertTrue(np.array_equal(i1, i2))
                self.assertEqual(meta1, meta2)

            self.assertEqual(zero_vocal_cross_donor, 0)
            self.assertLess(max_lin_err, 1e-6)
            self.assertAlmostEqual(mode_counts["pure_inst"] / 4000.0, 0.03, delta=0.012)
            self.assertAlmostEqual(mode_counts["paired"] / 4000.0, 0.485, delta=0.025)
            self.assertAlmostEqual(mode_counts["cross_mix"] / 4000.0, 0.485, delta=0.025)
        finally:
            rmtree_force(tmp)

    def test_05_checkpoint_resume_parity_and_pilot_report_vs_exp21_step34000(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA BF16 required for Exp22 checkpoint parity GPU test")

        cfg, _ = bind()
        cfg_aug = cfg["data_exp22"]
        runtime = setup_deterministic_cuda(cfg["seed"])
        tmp = Path(mkdtemp(prefix="exp22_test_ckpt_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            record = provenance(cfg, {"synthetic": True}, runtime, "unit_test")
            ckpt_dir = tmp / "run"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            device = torch.device("cuda")

            def _dummy_val(score: float) -> dict:
                macro = {
                    "vocal_sdr_db": score,
                    "instrumental_sdr_db": 15.0,
                    "v_side_sdr_db": 3.0,
                    "i_side_sdr_db": 11.0,
                    "abs_vocal_bleed_coeff": 0.1,
                    "signed_vocal_bleed_coeff": 0.1,
                    "inst_to_vocal_bleed_coeff": 0.04,
                }
                return {"raw": {"artist_macro": macro}, "ema": {"artist_macro": macro}}

            with Exp22DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader, sdpa_kernel(BACKENDS):
                full_run = Experiment22(cfg, record["identity"], device)
                for step_idx in range(4):
                    batch, _ = loader.batch(step_idx, device=device)
                    full_run.update(batch)
                expected_raw = model_digest(full_run.model)
                expected_ema = ema_digest(full_run.ema)
                expected_lr = full_run.optimizer.param_groups[0]["lr"]

            seed_all(cfg["seed"], deterministic=True)
            store = Exp22CheckpointStore(ckpt_dir, record["identity"], milestone_every=2)
            with Exp22DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader1, sdpa_kernel(BACKENDS):
                r1 = Experiment22(cfg, record["identity"], device)
                write_json(ckpt_dir / "run.json", record)
                store.commit(r1.state())
                for step_idx in range(2):
                    batch, _ = loader1.batch(step_idx, device=device)
                    r1.update(batch)
                    if should_validate_step(r1.step, pilot_steps=2, pilot_every=1, long_every=2):
                        r1.record(_dummy_val(1.0 + 0.1 * r1.step))
                        store.commit(r1.state())

            seed_all(cfg["seed"], deterministic=True)
            with Exp22DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader2, sdpa_kernel(BACKENDS):
                r2 = Experiment22(cfg, record["identity"], device)
                r2.restore(store.recover())
                self.assertEqual(r2.step, 2)
                while r2.step < 4:
                    batch, _ = loader2.batch(r2.step, device=device)
                    r2.update(batch)
                    if should_validate_step(r2.step, pilot_steps=2, pilot_every=1, long_every=2):
                        r2.record(_dummy_val(1.0 + 0.1 * r2.step))
                        store.commit(r2.state())
                        write_live_progress_report(ckpt_dir, cfg, r2.history, 4)

                self.assertEqual(model_digest(r2.model), expected_raw)
                self.assertEqual(ema_digest(r2.ema), expected_ema)
                self.assertAlmostEqual(r2.optimizer.param_groups[0]["lr"], expected_lr, places=12)

            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((ckpt_dir / "best_ema.pt").is_file())
            self.assertTrue((ckpt_dir / "checkpoints" / "milestone_step_000002.pt").is_file())
            self.assertTrue((ckpt_dir / "EXP22_PROGRESS.md").is_file())

            # Synthetic pilot report vs Exp10 (step 6000) and Exp21 (best_ema step 34000 & step 6000)
            dev = {
                SUNNYSIDEUP_SPARSE_UUID: {"artist_key": "sunnysideup"},
                **{f"u{i}": {"artist_key": f"a{i}"} for i in range(1, 7)},
            }

            def make_val(v_sdr, i_sdr, vs_sdr, is_sdr, bleed):
                songs = [
                    {
                        "uuid": uuid,
                        "artist_key": row["artist_key"],
                        "vocal_sdr_db": v_sdr,
                        "instrumental_sdr_db": i_sdr,
                        "v_side_sdr_db": vs_sdr,
                        "i_side_sdr_db": is_sdr,
                        "abs_vocal_bleed_coeff": bleed,
                        "signed_vocal_bleed_coeff": bleed,
                        "vocal_si_sdr_db": v_sdr,
                        "instrumental_si_sdr_db": i_sdr,
                        "inst_to_vocal_bleed_coeff": 0.05,
                        "mixture_max_abs": 1e-6,
                    }
                    for uuid, row in dev.items()
                ]
                macro = artist_macro_exp22(songs)
                return {"raw": {"songs": songs, "artist_macro": macro}, "ema": {"songs": songs, "artist_macro": macro}}

            exp10_val = make_val(6.2, 13.0, 1.5, 9.2, 0.20)
            exp21_6k = make_val(6.5, 13.1, 1.7, 9.4, 0.22)
            exp21_34k = make_val(7.59, 14.94, 2.43, 10.18, 0.17)
            exp22_6k = make_val(7.0, 13.8, 2.1, 9.8, 0.14)

            rep_dir = tmp / "rep"
            rep_dir.mkdir(parents=True, exist_ok=True)
            write_json(rep_dir / "validation_history.json", [{"step": 6000, "validation": exp22_6k}])
            p10 = tmp / "exp10.json"
            p21 = tmp / "exp21.json"
            write_json(p10, [{"step": 6000, "validation": exp10_val}])
            write_json(p21, [{"step": 6000, "validation": exp21_6k}, {"step": 34000, "validation": exp21_34k}])

            rep = generate_pilot_report(rep_dir, cfg, dev, exp10_history_path=p10, exp21_history_path=p21)
            self.assertEqual(rep["gate_evaluation"]["decision"], "GO")
            self.assertIsNotNone(rep["comparison_vs_exp21_best_ema"])
            self.assertIsNotNone(rep["comparison_vs_exp21_step6000"])
            md = (rep_dir / "EXP22_PILOT_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Exp21 best_ema.pt (Step 34000)", md)
            self.assertIn("Matched Step 6,000", md)
        finally:
            rmtree_force(tmp)


if __name__ == "__main__":
    unittest.main()
