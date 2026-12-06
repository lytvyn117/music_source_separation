"""Unit tests for Exp20 SeparatorExp20, silence-safe data pipeline, zero-vocal loss audit, and runner."""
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
EXP20_DIR = TESTS_DIR.parent
REPO_ROOT = EXP20_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import Store, write_json
from data_exp20 import (
    DEFAULT_RMS_HOP_FRAMES,
    ArtistBalancedSampler,
    Exp20DataLoader,
    apply_vocal_stereo_aug,
    augment_pure_instrumental,
    augment_stems,
    compute_song_index_entry,
    constant_power_pan_gains,
    rmtree_force,
    sample_rng,
    verify_train_cache,
)
from loss_candidates import WEIGHTS as LOSS_WEIGHTS, normalized_mse_loss
from model_exp20 import MASK_CAP, RMS_ANCHOR, RMS_FLOOR, SeparatorExp20, radial_mask_cap
from scratch_model import RATE, SEGMENT, Separator, seed_all
from scratch_train import model_digest
from train_exp20 import (
    BACKENDS,
    SUNNYSIDEUP_SPARSE_UUID,
    Experiment20,
    _render_pilot_markdown,
    artist_macro_exp20,
    bind,
    ema_digest,
    evaluate_pilot_gates,
    exact_artist_permutation_test,
    provenance,
    setup_deterministic_cuda,
    song_metrics_exp20,
    summarize_exp19_comparison,
)


def _write_synthetic_song(cache_dir: Path, uuid: str, vocal_lr: np.ndarray, inst_lr: np.ndarray) -> Path:
    frames = vocal_lr.shape[1]
    assert inst_lr.shape == (2, frames)
    npy_path = cache_dir / f"{uuid}.npy"
    arr = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float32, shape=(2, frames, 2))
    arr[0] = vocal_lr.T.astype(np.float32)
    arr[1] = inst_lr.T.astype(np.float32)
    arr.flush()
    arr._mmap.close()
    return npy_path


def _build_synthetic_cache(root: Path, cfg_data: dict) -> tuple[Path, dict]:
    cache_dir = root / "synth_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = SEGMENT * 2  # 8 seconds = 352,800 frames
    t = np.arange(frames, dtype=np.float64) / RATE
    hop = int(cfg_data.get("rms_hop_frames", DEFAULT_RMS_HOP_FRAMES))

    specs = [
        ("song-mono", "artist-a", "mono"),
        ("song-stereo", "artist-b", "stereo"),
        ("song-hot", "artist-c", "hot"),
        ("song-quiet", "artist-a", "quiet"),
    ]
    songs_meta = {}
    frames_by_uuid = {}
    songs_index = {}
    for idx, (uuid, artist, kind) in enumerate(specs):
        base_v = 0.08 * np.sin(2.0 * np.pi * (220.0 + 30 * idx) * t)
        base_i = 0.12 * np.cos(2.0 * np.pi * (110.0 + 15 * idx) * t)
        if kind == "mono":
            vocal_lr = np.stack([base_v, base_v], axis=0)
            inst_lr = np.stack([base_i, 0.8 * base_i], axis=0)
        elif kind == "stereo":
            v_l = base_v + 0.03 * np.sin(2.0 * np.pi * 330.0 * t)
            v_r = base_v - 0.03 * np.sin(2.0 * np.pi * 330.0 * t)
            vocal_lr = np.stack([v_l, v_r], axis=0)
            inst_lr = np.stack([base_i, 0.9 * base_i], axis=0)
        elif kind == "hot":
            hot_v = 0.95 * np.sin(2.0 * np.pi * 260.0 * t)
            hot_i = 0.95 * np.sin(2.0 * np.pi * 260.0 * t)
            vocal_lr = np.stack([hot_v, 0.7 * hot_v], axis=0)
            inst_lr = np.stack([hot_i, 0.8 * hot_i], axis=0)
        else:
            q_v = 0.002 * np.sin(2.0 * np.pi * 200.0 * t)
            q_v[frames // 2 :] *= 3.0
            vocal_lr = np.stack([q_v, q_v], axis=0)
            inst_lr = np.stack([base_i, base_i], axis=0)

        npy_path = _write_synthetic_song(cache_dir, uuid, vocal_lr, inst_lr)
        songs_meta[uuid] = {"uuid": uuid, "artist_key": artist}
        frames_by_uuid[uuid] = frames
        songs_index[uuid] = compute_song_index_entry(
            npy_path,
            uuid,
            artist,
            frames,
            rms_hop_frames=hop,
        )

    index_payload = {
        "schema": 1,
        "sample_rate": RATE,
        "segment_frames": SEGMENT,
        "rms_hop_frames": hop,
        "num_songs": len(songs_index),
        "num_artists": len({v["artist_key"] for v in songs_index.values()}),
        "total_frames": sum(frames_by_uuid.values()),
        "total_bytes": sum(v["bytes"] for v in songs_index.values()),
        "songs": songs_index,
    }
    write_json(cache_dir / "cache_index.json", index_payload)
    verified = verify_train_cache(
        cache_dir,
        songs_meta,
        frames_by_uuid,
        rms_hop_frames=hop,
        segment_frames=SEGMENT,
    )
    return cache_dir, verified


class TestExp20(unittest.TestCase):
    def test_01_separator_exp20_params_and_seed909_digest(self):
        cfg, _ = bind()
        seed_all(909, deterministic=True)
        base = Separator(checkpoint_blocks=True)
        seed_all(909, deterministic=True)
        model = SeparatorExp20(checkpoint_blocks=True)

        self.assertEqual(sum(p.numel() for p in model.parameters()), 11662596)
        self.assertEqual(cfg["expected_model_parameters"], 11662596)
        self.assertEqual(
            [k for k, _ in model.named_parameters()],
            [k for k, _ in base.named_parameters()],
        )
        self.assertEqual(
            model_digest(model),
            "7435ad43ee0c221947b359befcfdd50ed35ad5a5cd1f1484c75be86b5edda557",
        )
        self.assertEqual(model_digest(model), model_digest(base))

    def test_02_fp32_rms_scale_equivariance_and_zero_input(self):
        seed_all(909, deterministic=True)
        model = SeparatorExp20(checkpoint_blocks=False).eval().requires_grad_(False)
        torch.manual_seed(42)
        x = 0.08 * torch.randn(2, 2, 16384, dtype=torch.float32)

        with torch.inference_mode():
            v_ref, i_ref = model(x)
            ref_v_peak = float(v_ref.abs().max())
            ref_i_peak = float(i_ref.abs().max())
            self.assertGreater(ref_v_peak, 1e-4)
            self.assertGreater(ref_i_peak, 1e-4)

            for scale in (0.1, 0.25, 0.5, 2.0, 4.0, 10.0):
                v_s, i_s = model(x * scale)
                v_rel_err = float((v_s - v_ref * scale).abs().max()) / (scale * ref_v_peak)
                i_rel_err = float((i_s - i_ref * scale).abs().max()) / (scale * ref_i_peak)
                mix_res = float((v_s + i_s - x * scale).abs().max()) / scale
                self.assertLess(v_rel_err, 1e-5, msg=f"Vocal equivariance failed at scale={scale}")
                self.assertLess(i_rel_err, 1e-5, msg=f"Inst equivariance failed at scale={scale}")
                self.assertLess(mix_res, 1e-5, msg=f"Mixture residual failed at scale={scale}")

            zeros = torch.zeros(2, 2, 16384, dtype=torch.float32)
            v_zero, i_zero, m_zero = model(zeros, return_mask=True)
            self.assertTrue(torch.isfinite(v_zero).all())
            self.assertTrue(torch.isfinite(i_zero).all())
            self.assertTrue(torch.isfinite(m_zero).all())
            self.assertEqual(float(v_zero.abs().max()), 0.0)
            self.assertEqual(float(i_zero.abs().max()), 0.0)
            self.assertEqual(RMS_ANCHOR, 0.06424)
            self.assertEqual(RMS_FLOOR, 1e-5)

    def test_03_mask_cap4_magnitude_and_origin_slope(self):
        # Small logits: radial_mask_cap(parts) ~= 0.5 * parts (matching Exp10's 2.0 / sqrt(16.0) = 0.5).
        eps = 1e-3
        small = torch.tensor([[[eps, 0.0], [0.0, eps], [0.6 * eps, -0.8 * eps]]], dtype=torch.float32)
        capped_small = radial_mask_cap(small)
        exp10_small = small * (2.0 * torch.rsqrt(16.0 + small.square().sum(dim=-1, keepdim=True)))
        self.assertLess(float((capped_small - 0.5 * small).abs().max()), 1e-7)
        self.assertLess(float((capped_small - exp10_small).abs().max()), 1e-7)

        # Large logits: strictly below 4.0 and exceeds 2.0.
        large = torch.tensor([[[10.0, 0.0], [8.0, 6.0], [50.0, -50.0], [1e4, 1e4]]], dtype=torch.float32)
        capped_large = radial_mask_cap(large)
        mags = torch.linalg.vector_norm(capped_large, dim=-1)
        self.assertTrue((mags > 2.0).all())
        self.assertTrue((mags < MASK_CAP).all())
        self.assertGreater(float(mags[..., -1]), 3.999)

        # End-to-end SeparatorExp20 mask output with amplified readout weights exceeds 2.0 and stays < 4.0.
        seed_all(909, deterministic=True)
        model = SeparatorExp20(checkpoint_blocks=False).eval().requires_grad_(False)
        with torch.no_grad():
            for head in model.readout:
                head.weight.mul_(200.0)
        x = 0.08 * torch.randn(1, 2, 16384, dtype=torch.float32)
        with torch.inference_mode():
            _, _, mask = model(x, return_mask=True)
        mask_mag = mask.abs()
        self.assertTrue(torch.isfinite(mask_mag).all())
        self.assertGreater(float(mask_mag.max()), 2.0)
        self.assertLess(float(mask_mag.max()), MASK_CAP)

    def test_04_sampling_distribution_10000_draws(self):
        cfg, roster = bind()
        cfg_data = dict(cfg["data_exp20"])

        # 1. Verify 60-song / 26-artist sqrt artist balance on the real roster.
        train = roster["train"]
        fake_index = {u: {"uuid": u, "artist_key": r["artist_key"]} for u, r in train.items()}
        sampler = ArtistBalancedSampler(fake_index)
        rng_art = random.Random(20261130)
        artist_counts: Counter[str] = Counter()
        for _ in range(10000):
            u = sampler.sample_song(rng_art)
            artist_counts[fake_index[u]["artist_key"]] += 1
        max_art_err = max(abs((artist_counts[a] / 10000.0) - sampler.artist_probs[a]) for a in sampler.artists)
        self.assertLess(max_art_err, 0.015)

        # 2. Verify 10,000 Exp20DataLoader draws: 10% pure-inst, 45% paired, 45% cross-mix, 75%/85% vocal-active.
        # Use compact segment/hop (2048/512) with 10s of bins where the first half is silent and second half is loud
        # so vocal-active vs uniform branch proportions and pure-inst zeroing are exercised directly over 10,000 draws.
        tmp = Path(mkdtemp(prefix="exp20_test_dist_"))
        try:
            cache_dir = tmp / "dist_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            hop = 512
            seg = 2048  # 4 hops
            frames = hop * 40  # 20,480 frames
            specs = [
                ("s-a1", "artist-a"),
                ("s-a2", "artist-a"),
                ("s-a3", "artist-a"),
                ("s-a4", "artist-a"),
                ("s-b1", "artist-b"),
            ]
            t = np.arange(frames, dtype=np.float64) / RATE
            songs_idx = {}
            for idx, (uuid, artist) in enumerate(specs):
                v_wave = np.zeros(frames, dtype=np.float64)
                v_wave[frames // 2 :] = 0.08 * np.sin(2.0 * np.pi * (220.0 + 20 * idx) * t[frames // 2 :])
                i_wave = 0.10 * np.cos(2.0 * np.pi * (110.0 + 10 * idx) * t)
                npy_path = _write_synthetic_song(
                    cache_dir,
                    uuid,
                    np.stack([v_wave, v_wave], axis=0),
                    np.stack([i_wave, 0.9 * i_wave], axis=0),
                )
                songs_idx[uuid] = compute_song_index_entry(npy_path, uuid, artist, frames, rms_hop_frames=hop)

            loader = Exp20DataLoader(
                cache_dir,
                {"songs": songs_idx},
                seed=909,
                cfg_data=cfg_data,
                batch_size=4,
                segment=seg,
            )
            with loader:
                mode_counts: Counter[str] = Counter()
                primary_artist_counts: Counter[str] = Counter()
                paired_active_branch = 0
                cross_active_branch = 0
                for step in range(2500):
                    for item_idx in range(4):
                        mix, voc, inst, meta = loader.sample_item(step, item_idx)
                        mode_counts[meta["sample_mode"]] += 1
                        if meta["sample_mode"] == "pure_inst":
                            primary_artist_counts[meta["inst_artist"]] += 1
                            self.assertTrue(meta["is_pure_inst"])
                            self.assertEqual(float(np.max(np.abs(voc))), 0.0)
                            self.assertTrue(np.array_equal(mix, inst))
                        elif meta["sample_mode"] == "paired":
                            primary_artist_counts[meta["vocal_artist"]] += 1
                            if meta["vocal_active_branch"]:
                                paired_active_branch += 1
                        else:
                            primary_artist_counts[meta["vocal_artist"]] += 1
                            if meta["vocal_active_branch"]:
                                cross_active_branch += 1

            total = 10000.0
            self.assertAlmostEqual(mode_counts["pure_inst"] / total, 0.10, delta=0.012)
            self.assertAlmostEqual(mode_counts["paired"] / total, 0.45, delta=0.020)
            self.assertAlmostEqual(mode_counts["cross_mix"] / total, 0.45, delta=0.020)
            self.assertAlmostEqual(paired_active_branch / mode_counts["paired"], 0.75, delta=0.025)
            self.assertAlmostEqual(cross_active_branch / mode_counts["cross_mix"], 0.85, delta=0.025)
            # artist-a has 4 songs (sqrt(4)=2), artist-b has 1 song (sqrt(1)=1) -> expected 2/3 vs 1/3
            self.assertAlmostEqual(primary_artist_counts["artist-a"] / total, 2.0 / 3.0, delta=0.025)
        finally:
            rmtree_force(tmp)

    def test_05_loss_and_backward_on_zero_vocal_batches(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA BF16 required for zero-vocal forward/backward audit")
        setup_deterministic_cuda(909)
        device = torch.device("cuda")
        w = LOSS_WEIGHTS["normalized_mse_bleed"]

        for use_bf16 in (False, True):
            for all_zero in (False, True):
                seed_all(909, deterministic=True)
                model = SeparatorExp20(checkpoint_blocks=True).to(device)
                model.zero_grad(set_to_none=True)
                g = torch.Generator(device=device).manual_seed(1234)
                inst = 0.10 * torch.randn(4, 2, SEGMENT, device=device, generator=g)
                voc = 0.08 * torch.randn(4, 2, SEGMENT, device=device, generator=g)
                if all_zero:
                    voc.zero_()
                else:
                    voc[0].zero_()
                    voc[2].zero_()
                mix = voc + inst

                with sdpa_kernel(BACKENDS), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    est, _ = model(mix)
                    terms = normalized_mse_loss(model, mix, est, voc)
                    loss = sum(w[k] * terms[k] for k in w)

                for name, val in terms.items():
                    self.assertTrue(torch.isfinite(val).item(), msg=f"Non-finite {name} (bf16={use_bf16}, all_zero={all_zero})")
                if all_zero:
                    self.assertEqual(float(terms["leakage"].item()), 0.0)
                self.assertTrue(torch.isfinite(loss).item())

                loss.backward()
                for pname, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, msg=f"Missing grad for {pname}")
                    self.assertTrue(torch.isfinite(p.grad).all().item(), msg=f"Non-finite grad for {pname}")

    def test_06_augmentation_invariants_and_order_independent_determinism(self):
        cfg, _ = bind()
        cfg_aug = cfg["data_exp20"]

        g_l, g_r = constant_power_pan_gains(1.5)
        self.assertAlmostEqual(0.5 * (g_l * g_l + g_r * g_r), 1.0, places=6)
        self.assertAlmostEqual(20.0 * math.log10(g_l / g_r), 1.5, places=6)

        t = np.arange(44100, dtype=np.float32) / 44100.0
        mono_wave = 0.1 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        mono_vocal = np.stack([mono_wave, mono_wave], axis=0)
        for i in range(25):
            v_out, meta = apply_vocal_stereo_aug(
                mono_vocal,
                random.Random(1000 + i),
                {**cfg_aug, "vocal_pan_prob": 1.0},
            )
            self.assertFalse(meta["vocal_side_scaled"])
            self.assertTrue(meta["vocal_panned"])
            self.assertEqual(v_out.shape, (2, 44100))

        stereo_vocal = np.stack(
            [
                mono_wave + 0.04 * np.cos(2.0 * np.pi * 330.0 * t),
                mono_wave - 0.04 * np.cos(2.0 * np.pi * 330.0 * t),
            ],
            axis=0,
        ).astype(np.float32)
        v_ms, ms_meta = apply_vocal_stereo_aug(
            stereo_vocal,
            random.Random(7),
            {**cfg_aug, "vocal_side_scale_prob": 1.0, "vocal_pan_prob": 0.0},
        )
        self.assertTrue(ms_meta["vocal_side_scaled"])
        mid_in = 0.5 * (stereo_vocal[0] + stereo_vocal[1])
        mid_out = 0.5 * (v_ms[0] + v_ms[1])
        self.assertLess(float(np.max(np.abs(mid_in - mid_out))), 1e-6)

        # Pure-instrumental augmentation invariants including hot peak clipping.
        hot_inst = np.stack([2.0 * mono_wave * 5.0, -2.0 * mono_wave * 5.0], axis=0).astype(np.float32)
        mix_pi, voc_pi, inst_pi, meta_pi = augment_pure_instrumental(hot_inst, random.Random(3), cfg_aug)
        self.assertTrue(meta_pi["is_pure_inst"])
        self.assertEqual(float(np.max(np.abs(voc_pi))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(mix_pi))), 0.99 + 1e-6)
        self.assertTrue(np.array_equal(mix_pi, inst_pi))

        # Paired L/R swap & polarity flip.
        asym_v = np.stack([mono_wave, 0.25 * mono_wave], axis=0)
        asym_i = np.stack([0.1 * mono_wave, 0.5 * mono_wave], axis=0)
        mix_sw, v_sw, i_sw, sw_meta = augment_stems(
            asym_v,
            asym_i,
            is_cross_mix=False,
            rng=random.Random(1),
            cfg_aug={
                **cfg_aug,
                "channel_swap_prob": 1.0,
                "polarity_invert_prob": 1.0,
                "vocal_pan_prob": 0.0,
                "vocal_side_scale_prob": 0.0,
                "paired_shared_gain_range": [1.0, 1.0],
                "paired_vocal_rel_gain_range": [1.0, 1.0],
            },
        )
        self.assertTrue(sw_meta["vocal_channel_swapped"] and sw_meta["inst_channel_swapped"])
        self.assertTrue(sw_meta["vocal_polarity_inverted"] and sw_meta["inst_polarity_inverted"])
        np.testing.assert_allclose(v_sw, -asym_v[::-1], atol=1e-6)
        np.testing.assert_allclose(i_sw, -asym_i[::-1], atol=1e-6)
        np.testing.assert_allclose(mix_sw, v_sw + i_sw, atol=1e-6)

        # End-to-end dataloader invariants & order-independent determinism.
        tmp = Path(mkdtemp(prefix="exp20_test_aug_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            with Exp20DataLoader(cache_dir, cache_idx, seed=909, cfg_data=cfg_aug, batch_size=4) as loader1:
                for step in range(50):
                    for item_idx in range(4):
                        mix, voc, inst, meta = loader1.sample_item(step, item_idx)
                        self.assertEqual(mix.dtype, np.float32)
                        self.assertEqual(voc.dtype, np.float32)
                        self.assertEqual(inst.dtype, np.float32)
                        self.assertEqual(mix.shape, (2, SEGMENT))
                        self.assertLess(float(np.max(np.abs(mix - (voc + inst)))), 1e-5)
                        self.assertLessEqual(float(np.max(np.abs(mix))), 0.99 + 1e-6)
                m1, v1, i1, meta1 = loader1.sample_item(37, 2)

            random.seed(123456)
            np.random.seed(654321)
            with Exp20DataLoader(cache_dir, cache_idx, seed=909, cfg_data=cfg_aug, batch_size=4) as loader2:
                _ = loader2.sample_item(0, 0)
                _ = loader2.sample_item(999, 3)
                m2, v2, i2, meta2 = loader2.sample_item(37, 2)

            self.assertTrue(np.array_equal(m1, m2))
            self.assertTrue(np.array_equal(v1, v2))
            self.assertTrue(np.array_equal(i1, i2))
            self.assertEqual(meta1, meta2)
        finally:
            rmtree_force(tmp)

    def test_07_checkpoint_save_resume_exact_parity(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA BF16 required for checkpoint parity GPU test")
        cfg, _ = bind()
        cfg_aug = cfg["data_exp20"]
        runtime = setup_deterministic_cuda(cfg["seed"])
        tmp = Path(mkdtemp(prefix="exp20_test_ckpt_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            record = provenance(cfg, {"synthetic": True}, runtime, "unit_test")
            ckpt_dir = tmp / "run"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            device = torch.device("cuda")

            with (
                Exp20DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader,
                Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store,
                sdpa_kernel(BACKENDS),
            ):
                run = Experiment20(cfg, store.identity, device)
                write_json(ckpt_dir / "run.json", record)
                for step_idx in range(4):
                    batch, _ = loader.batch(step_idx, device=device)
                    run.update(batch)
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
                expected_raw = model_digest(run.raw.model)
                expected_ema = ema_digest(run.ema)

            seed_all(cfg["seed"], deterministic=True)
            with (
                Exp20DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader2,
                Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store,
                sdpa_kernel(BACKENDS),
            ):
                resumed = Experiment20(cfg, store.identity, device)
                resumed.restore(store.recover())
                self.assertEqual(resumed.step, 2)
                while resumed.step < 4:
                    batch, _ = loader2.batch(resumed.step, device=device)
                    resumed.update(batch)
                self.assertEqual(model_digest(resumed.raw.model), expected_raw)
                self.assertEqual(ema_digest(resumed.ema), expected_ema)
        finally:
            rmtree_force(tmp)

    def test_08_metrics_gates_vs_exp10_and_exp19_recovery_summary(self):
        t = np.arange(RATE * 2, dtype=np.float32) / RATE
        vocals = np.stack(
            [
                0.2 * np.sin(2.0 * np.pi * 220.0 * t),
                0.15 * np.sin(2.0 * np.pi * 220.0 * t + 0.3),
            ],
            axis=0,
        )
        inst = np.stack(
            [
                0.3 * np.cos(2.0 * np.pi * 110.0 * t),
                0.25 * np.cos(2.0 * np.pi * 110.0 * t + 0.2),
            ],
            axis=0,
        )
        mix = vocals + inst
        pred_v = (vocals + 0.01 * inst).astype(np.float32)
        pred_i = (mix - pred_v).astype(np.float32)
        m = song_metrics_exp20(mix, vocals, inst, pred_v, pred_i)
        for key in (
            "vocal_sdr_db",
            "instrumental_sdr_db",
            "v_side_sdr_db",
            "i_side_sdr_db",
            "abs_vocal_bleed_coeff",
            "signed_vocal_bleed_coeff",
            "vocal_si_sdr_db",
            "instrumental_si_sdr_db",
            "inst_to_vocal_bleed_coeff",
        ):
            self.assertIn(key, m)
            self.assertTrue(math.isfinite(m[key]))

        deltas = {f"a{i}": 0.25 for i in range(7)}
        perm = exact_artist_permutation_test(deltas, higher_is_better=True)
        self.assertEqual(perm["n_artists"], 7)
        self.assertEqual(perm["n_sign_assignments"], 128)
        self.assertAlmostEqual(perm["exact_p_two_sided"], 2.0 / 128.0, places=9)

        cfg, _ = bind()
        gates = cfg["pilot_gates_step_6000"]
        dev = {
            SUNNYSIDEUP_SPARSE_UUID: {"artist_key": "sunnysideup"},
            **{f"u{i}": {"artist_key": f"a{i}"} for i in range(1, 7)},
        }

        def make_val(v_sdr, i_sdr, vs_sdr, is_sdr, bleed, sparse_inst_sdr=None):
            songs = []
            for uuid, row in dev.items():
                songs.append(
                    {
                        "uuid": uuid,
                        "artist_key": row["artist_key"],
                        "vocal_sdr_db": v_sdr,
                        "instrumental_sdr_db": sparse_inst_sdr if (sparse_inst_sdr is not None and uuid == SUNNYSIDEUP_SPARSE_UUID) else i_sdr,
                        "v_side_sdr_db": vs_sdr,
                        "i_side_sdr_db": is_sdr,
                        "abs_vocal_bleed_coeff": bleed,
                        "signed_vocal_bleed_coeff": -bleed,
                        "vocal_si_sdr_db": v_sdr,
                        "instrumental_si_sdr_db": i_sdr,
                        "inst_to_vocal_bleed_coeff": 0.02,
                        "mixture_max_abs": 1e-6,
                    }
                )
            macro = artist_macro_exp20(songs)
            return {
                "raw": {"songs": songs, "artist_macro": macro},
                "ema": {"songs": songs, "artist_macro": macro},
            }

        exp10_val = make_val(8.0, 14.0, 2.5, 10.0, 0.15, sparse_inst_sdr=18.5)
        exp19_val = make_val(8.39, 13.70, 2.76, 10.05, 0.145, sparse_inst_sdr=13.2)
        go_val = make_val(8.42, 14.20, 2.80, 10.20, 0.140, sparse_inst_sdr=18.8)
        nogo_val = make_val(7.90, 13.80, 2.40, 9.90, 0.180)
        inc_val = make_val(8.05, 14.02, 2.55, 10.00, 0.150)

        gate_go = evaluate_pilot_gates(go_val, exp10_val, dev, gates, True)
        self.assertEqual(gate_go["decision"], "GO")
        self.assertEqual(evaluate_pilot_gates(go_val, exp10_val, dev, gates, False)["decision"], "NO_GO")
        self.assertEqual(evaluate_pilot_gates(nogo_val, exp10_val, dev, gates, True)["decision"], "NO_GO")
        self.assertEqual(evaluate_pilot_gates(inc_val, exp10_val, dev, gates, True)["decision"], "INCONCLUSIVE")

        comp19 = summarize_exp19_comparison(go_val, exp19_val, dev, exp10_val=exp10_val)
        sparse_rec = comp19["silence_bleed_recovery"]["ema"]["sparse_song_8a6c9c1f"]["metrics"]["instrumental_sdr_db"]
        self.assertAlmostEqual(sparse_rec["delta_vs_exp19"], 5.6, places=4)
        self.assertAlmostEqual(sparse_rec["delta_vs_exp10"], 0.3, places=4)

        md = _render_pilot_markdown(
            {
                "generated_utc": "2026-11-30T00:00:00+00:00",
                "exp20_step_6000": go_val,
                "gate_evaluation": gate_go,
                "comparison_vs_exp19": comp19,
                "comparison_vs_exp12": None,
            }
        )
        self.assertIn("Step-6,000 vs Exp19", md)
        self.assertIn(SUNNYSIDEUP_SPARSE_UUID, md)


if __name__ == "__main__":
    unittest.main()
