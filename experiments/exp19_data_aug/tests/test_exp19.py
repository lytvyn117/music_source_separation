"""Unit tests for Exp19 unified cache, artist-balanced & vocal-active sampling, augmentations, and runner."""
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
EXP19_DIR = TESTS_DIR.parent
REPO_ROOT = EXP19_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP19_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import Store, write_json
from data_exp19 import (
    DEFAULT_RMS_HOP_FRAMES,
    ArtistBalancedSampler,
    Exp19DataLoader,
    apply_vocal_stereo_aug,
    augment_stems,
    compute_song_index_entry,
    constant_power_pan_gains,
    rmtree_force,
    sample_rng,
    sample_vocal_crop_offset,
    verify_train_cache,
    window_vocal_rms_at_offset,
)
from scratch_model import RATE, SEGMENT, Separator, seed_all
from scratch_train import model_digest
from train_exp19 import (
    BACKENDS,
    Experiment19,
    artist_macro_exp19,
    bind,
    ema_digest,
    evaluate_pilot_gates,
    exact_artist_permutation_test,
    provenance,
    setup_deterministic_cuda,
    song_metrics_exp19,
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
            q_v[frames // 2 :] *= 3.0  # slightly louder second half (0.006 < 0.01)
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


class TestExp19(unittest.TestCase):
    def test_01_separator_params_and_seed909_digest(self):
        cfg, _ = bind()
        seed_all(909, deterministic=True)
        model = Separator(checkpoint_blocks=True)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 11662596)
        self.assertEqual(
            model_digest(model),
            "7435ad43ee0c221947b359befcfdd50ed35ad5a5cd1f1484c75be86b5edda557",
        )
        self.assertEqual(cfg["expected_model_parameters"], 11662596)

    def test_02_manifest_60_songs_26_artists_no_shards(self):
        _, roster = bind()
        train = roster["train"]
        dev = roster["development"]
        frames_by_uuid = roster["shard_plan"]["frames_by_uuid"]
        self.assertEqual(len(train), 60)
        train_artists = {row["artist_key"] for row in train.values()}
        dev_artists = {row["artist_key"] for row in dev.values()}
        self.assertEqual(len(train_artists), 26)
        self.assertFalse(train.keys() & dev.keys())
        self.assertFalse(train_artists & dev_artists)

        # Verify zero shard rotation: sampler reaches all 3 legacy shards in one short window.
        shard_of = {
            uuid: shard_idx
            for shard_idx, shard in enumerate(roster["shard_plan"]["shards"])
            for uuid in shard
        }
        fake_index = {
            uuid: {
                "uuid": uuid,
                "artist_key": row["artist_key"],
                "num_frames": frames_by_uuid[uuid],
            }
            for uuid, row in train.items()
        }
        sampler = ArtistBalancedSampler(fake_index)
        seen_shards = set()
        for step in range(8):
            for item_idx in range(4):
                rng = sample_rng(909, step, item_idx)
                seen_shards.add(shard_of[sampler.sample_song(rng)])
        self.assertEqual(seen_shards, {0, 1, 2})

    def test_03_sqrt_artist_balancing_10000_draws(self):
        _, roster = bind()
        train = roster["train"]
        fake_index = {
            uuid: {"uuid": uuid, "artist_key": row["artist_key"]}
            for uuid, row in train.items()
        }
        sampler = ArtistBalancedSampler(fake_index)
        rng = random.Random(20261130)
        artist_counts: Counter[str] = Counter()
        song_counts: Counter[str] = Counter()
        n_draws = 10000
        for _ in range(n_draws):
            uuid = sampler.sample_song(rng)
            song_counts[uuid] += 1
            artist_counts[fake_index[uuid]["artist_key"]] += 1

        self.assertEqual(len(song_counts), 60)
        max_abs_err = max(
            abs((artist_counts[a] / n_draws) - sampler.artist_probs[a])
            for a in sampler.artists
        )
        self.assertLess(max_abs_err, 0.015)

        # Verify firefly (9 songs) is downweighted vs naive 9/60 = 0.150.
        self.assertAlmostEqual(sampler.artist_probs["firefly"], 0.0803, delta=0.002)
        self.assertLess(artist_counts["firefly"] / n_draws, 0.095)

        # Verify within-artist uniform spread for firefly (9 songs).
        firefly_songs = sampler.songs_by_artist["firefly"]
        firefly_counts = [song_counts[u] for u in firefly_songs]
        mean_ff = sum(firefly_counts) / len(firefly_counts)
        for c in firefly_counts:
            self.assertLess(abs(c - mean_ff) / mean_ff, 0.35)

    def test_04_vocal_active_sampler_and_quiet_fallback(self):
        hop = DEFAULT_RMS_HOP_FRAMES
        n_bins = 200  # 100 seconds
        bins = [0.0005] * n_bins
        for b in range(40, 80):
            bins[b] = 0.08
        for b in range(140, 170):
            bins[b] = 0.05
        song_entry = {
            "uuid": "synth-active",
            "num_frames": n_bins * hop + 123,
            "rms_hop_frames": hop,
            "vocal_rms_0p5s": bins,
        }

        rng = random.Random(42)
        active_branch_count = 0
        active_branch_offsets = []
        uniform_silent_count = 0
        n_draws = 4000
        for _ in range(n_draws):
            offset, is_active_branch, win_rms = sample_vocal_crop_offset(
                song_entry,
                rng,
                segment=SEGMENT,
                p_vocal_active=0.85,
                rms_threshold=0.01,
                quiet_top_fraction=0.25,
            )
            self.assertGreaterEqual(offset, 0)
            self.assertLessEqual(offset + SEGMENT, song_entry["num_frames"])
            if is_active_branch:
                active_branch_count += 1
                active_branch_offsets.append(offset)
                self.assertGreaterEqual(win_rms, 0.01 - 1e-9)
            else:
                if win_rms < 0.005:
                    uniform_silent_count += 1

        active_frac = active_branch_count / n_draws
        self.assertGreaterEqual(active_frac, 0.825)
        self.assertLessEqual(active_frac, 0.875)
        self.assertGreater(uniform_silent_count, 50)
        # Confirm continuous sample-level jitter breaks hop alignment.
        self.assertTrue(any((off % hop) != 0 for off in active_branch_offsets))

        # Quiet song fallback: all bins below 0.01, top quartile at 0.006 vs 0.001.
        quiet_bins = [0.001] * 80
        for b in range(60, 80):
            quiet_bins[b] = 0.006
        quiet_entry = {
            "uuid": "synth-quiet",
            "num_frames": 80 * hop,
            "rms_hop_frames": hop,
            "vocal_rms_0p5s": quiet_bins,
        }
        # n_grid = 73, top 25% = ceil(0.25 * 73) = 19 loudest windows (k = 54..72).
        min_top_rms = math.sqrt((6 * (0.001 ** 2) + 2 * (0.006 ** 2)) / 8.0)
        for i in range(500):
            q_rng = sample_rng(123, i, 0)
            offset, is_active_branch, win_rms = sample_vocal_crop_offset(
                quiet_entry,
                q_rng,
                segment=SEGMENT,
                p_vocal_active=1.0,
                rms_threshold=0.01,
                quiet_top_fraction=0.25,
            )
            self.assertTrue(is_active_branch)
            self.assertGreaterEqual(win_rms, min_top_rms - 1e-9)
            self.assertGreaterEqual(offset, 54 * hop)

    def test_05_augmentation_invariants_and_mono_pan(self):
        cfg, _ = bind()
        cfg_aug = cfg["data_exp19"]

        # Direct constant-power pan check on pure mono vocal.
        g_l, g_r = constant_power_pan_gains(1.5)
        self.assertAlmostEqual(0.5 * (g_l * g_l + g_r * g_r), 1.0, places=6)
        self.assertAlmostEqual(20.0 * math.log10(g_l / g_r), 1.5, places=6)

        t = np.arange(44100, dtype=np.float32) / 44100.0
        mono_wave = 0.1 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        mono_vocal = np.stack([mono_wave, mono_wave], axis=0)
        pan_hits = 0
        for i in range(50):
            v_out, meta = apply_vocal_stereo_aug(
                mono_vocal,
                random.Random(1000 + i),
                {**cfg_aug, "vocal_pan_prob": 1.0},
            )
            self.assertFalse(meta["vocal_side_scaled"])  # mono vocal skips M/S scaling
            self.assertTrue(meta["vocal_panned"])
            side = 0.5 * (v_out[0] - v_out[1])
            side_rms = float(np.sqrt(np.mean(side * side)))
            if abs(meta["vocal_pan_db"]) > 0.05:
                self.assertGreater(side_rms, 1e-4)
                pan_hits += 1
        self.assertGreater(pan_hits, 40)

        # Direct M/S scaling check: leaves Mid intact on stereo vocal.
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

        # Direct L/R swap and polarity flip check on augment_stems.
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

        # End-to-end dataloader invariants over 600 draws on synthetic cache.
        tmp = Path(mkdtemp(prefix="exp19_test_aug_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            cross_count = 0
            with Exp19DataLoader(cache_dir, cache_idx, seed=909, cfg_data=cfg_aug, batch_size=4) as loader:
                for step in range(150):
                    for item_idx in range(4):
                        mix, voc, inst, meta = loader.sample_item(step, item_idx)
                        self.assertEqual(mix.dtype, np.float32)
                        self.assertEqual(voc.dtype, np.float32)
                        self.assertEqual(inst.dtype, np.float32)
                        self.assertEqual(mix.shape, (2, SEGMENT))
                        lin_err = float(np.max(np.abs(mix - (voc + inst))))
                        self.assertLess(lin_err, 1e-5)
                        self.assertLessEqual(float(np.max(np.abs(mix))), 0.99 + 1e-6)
                        if meta["is_cross_mix"]:
                            cross_count += 1
                            self.assertNotEqual(meta["vocal_uuid"], meta["inst_uuid"])
                        else:
                            self.assertEqual(meta["vocal_uuid"], meta["inst_uuid"])
                            self.assertEqual(meta["vocal_offset"], meta["inst_offset"])
            cross_frac = cross_count / 600.0
            self.assertGreaterEqual(cross_frac, 0.44)
            self.assertLessEqual(cross_frac, 0.56)
        finally:
            rmtree_force(tmp)

    def test_06_deterministic_sample_reproducibility_order_independent(self):
        cfg, _ = bind()
        cfg_aug = cfg["data_exp19"]
        tmp = Path(mkdtemp(prefix="exp19_test_det_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            with Exp19DataLoader(cache_dir, cache_idx, seed=909, cfg_data=cfg_aug, batch_size=4) as loader1:
                m1, v1, i1, meta1 = loader1.sample_item(37, 2)

            # Mutate global RNGs and sample different steps/items first.
            random.seed(123456)
            np.random.seed(654321)
            with Exp19DataLoader(cache_dir, cache_idx, seed=909, cfg_data=cfg_aug, batch_size=4) as loader2:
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
        cfg_aug = cfg["data_exp19"]
        runtime = setup_deterministic_cuda(cfg["seed"])
        tmp = Path(mkdtemp(prefix="exp19_test_ckpt_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug)
            record = provenance(cfg, {"synthetic": True}, runtime, "unit_test")
            ckpt_dir = tmp / "run"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            device = torch.device("cuda")

            with (
                Exp19DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader,
                Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store,
                sdpa_kernel(BACKENDS),
            ):
                run = Experiment19(cfg, store.identity, device)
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
                Exp19DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader2,
                Store(ckpt_dir, record["identity"], interval=2, maximum=cfg["t_max"]) as store,
                sdpa_kernel(BACKENDS),
            ):
                resumed = Experiment19(cfg, store.identity, device)
                resumed.restore(store.recover())
                self.assertEqual(resumed.step, 2)
                while resumed.step < 4:
                    batch, _ = loader2.batch(resumed.step, device=device)
                    resumed.update(batch)
                self.assertEqual(model_digest(resumed.raw.model), expected_raw)
                self.assertEqual(ema_digest(resumed.ema), expected_ema)
        finally:
            rmtree_force(tmp)

    def test_08_extended_metrics_permutation_and_pilot_gates(self):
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
        m = song_metrics_exp19(mix, vocals, inst, pred_v, pred_i)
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

        # Exact 128-permutation test (7 artists).
        deltas = {f"a{i}": 0.25 for i in range(7)}
        perm = exact_artist_permutation_test(deltas, higher_is_better=True)
        self.assertEqual(perm["n_artists"], 7)
        self.assertEqual(perm["n_sign_assignments"], 128)
        self.assertAlmostEqual(perm["exact_p_two_sided"], 2.0 / 128.0, places=9)
        self.assertEqual(perm["artists_improved"], 7)

        # Pilot gates GO / NO_GO / INCONCLUSIVE checks.
        cfg, _ = bind()
        gates = cfg["pilot_gates_step_6000"]
        dev = {f"u{i}": {"artist_key": f"a{i}"} for i in range(7)}

        def make_val(v_sdr, i_sdr, vs_sdr, is_sdr, bleed):
            songs = [
                {
                    "uuid": f"u{i}",
                    "artist_key": f"a{i}",
                    "vocal_sdr_db": v_sdr,
                    "instrumental_sdr_db": i_sdr,
                    "v_side_sdr_db": vs_sdr,
                    "i_side_sdr_db": is_sdr,
                    "abs_vocal_bleed_coeff": bleed,
                    "signed_vocal_bleed_coeff": -bleed,
                    "mixture_max_abs": 1e-6,
                }
                for i in range(7)
            ]
            macro = artist_macro_exp19(
                songs,
                metrics=(
                    "vocal_sdr_db",
                    "instrumental_sdr_db",
                    "v_side_sdr_db",
                    "i_side_sdr_db",
                    "abs_vocal_bleed_coeff",
                    "signed_vocal_bleed_coeff",
                ),
            )
            return {
                "raw": {"songs": songs, "artist_macro": macro},
                "ema": {"songs": songs, "artist_macro": macro},
            }

        base = make_val(8.0, 14.0, 2.5, 10.0, 0.15)
        go_val = make_val(8.25, 14.15, 2.75, 10.2, 0.14)
        nogo_val = make_val(7.90, 13.8, 2.4, 9.9, 0.18)
        inc_val = make_val(8.05, 14.02, 2.55, 10.0, 0.15)

        self.assertEqual(evaluate_pilot_gates(go_val, base, dev, gates, True)["decision"], "GO")
        self.assertEqual(evaluate_pilot_gates(go_val, base, dev, gates, False)["decision"], "NO_GO")
        self.assertEqual(evaluate_pilot_gates(nogo_val, base, dev, gates, True)["decision"], "NO_GO")
        self.assertEqual(evaluate_pilot_gates(inc_val, base, dev, gates, True)["decision"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
