"""Unit tests for Exp21 multi-dataset cache builder, data pipeline, model parity, GPU checkpoint/resume, and pilot reporting."""
import sys

sys.dont_write_bytecode = True

from collections import Counter
import copy
import io
import json
import math
from pathlib import Path
import random
import struct
from tempfile import mkdtemp
import unittest
import zipfile

import numpy as np
import soundfile as sf
import torch
from torch.nn.attention import sdpa_kernel

TESTS_DIR = Path(__file__).resolve().parent
EXP21_DIR = TESTS_DIR.parent
REPO_ROOT = EXP21_DIR.parent
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cache_exp21 import (
    RestrictedMusdbArchive,
    build_exp21_cache,
    compute_acoustic_bleed_metrics,
    load_and_align_moisesdb_song,
    write_song_npy_atomic,
)
from checkpoint import write_json
from data_exp21 import (
    DEFAULT_RMS_HOP_FRAMES,
    ArtistBalancedSampler,
    Exp21DataLoader,
    apply_vocal_stereo_aug,
    augment_pure_instrumental,
    augment_stems,
    compute_song_index_entry_exp21,
    constant_power_pan_gains,
    rmtree_force,
    verify_train_cache_exp21,
)
from loss_candidates import WEIGHTS as LOSS_WEIGHTS, normalized_mse_loss
from model_exp20 import SeparatorExp20
from scratch_model import RATE, SEGMENT, Separator, seed_all
from scratch_train import model_digest
from train_exp21 import (
    BACKENDS,
    SUNNYSIDEUP_SPARSE_UUID,
    Exp21CheckpointStore,
    Experiment21,
    _render_pilot_markdown,
    artist_macro_exp21,
    bind,
    ema_digest,
    evaluate_pilot_gates,
    generate_pilot_report,
    provenance,
    setup_deterministic_cuda,
    should_validate_step,
    summarize_exp_comparison,
    write_live_progress_report,
)


def _wav_bytes_with_bext(audio_frames_ch: np.ndarray, sr: int = RATE, bext_time_ref: int | None = 158760000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio_frames_ch, sr, format="WAV", subtype="PCM_24")
    raw = bytearray(buf.getvalue())
    if bext_time_ref is not None:
        bext_payload = bytearray(602)
        struct.pack_into("<Q", bext_payload, 338, int(bext_time_ref))
        chunk = b"bext" + struct.pack("<I", len(bext_payload)) + bytes(bext_payload)
        raw.extend(chunk)
        struct.pack_into("<I", raw, 4, len(raw) - 8)
    return bytes(raw)


def _add_moises_song_to_zip(
    zf: zipfile.ZipFile,
    uuid: str,
    artist: str,
    voc_frames: np.ndarray,
    inst_frames: np.ndarray,
    *,
    voc_bext: int | None = 158760000,
    inst_bext: int | None = 158760000,
    voc_has_bleed: bool = False,
    inst_has_bleed: bool = False,
) -> dict:
    prefix = f"moisesdb/moisesdb_v0.1/{uuid}"
    v_id = f"{uuid}-v1"
    i_id = f"{uuid}-i1"
    v_wav = _wav_bytes_with_bext(voc_frames, bext_time_ref=voc_bext)
    i_wav = _wav_bytes_with_bext(inst_frames, bext_time_ref=inst_bext)
    v_entry = f"{prefix}/vocals/{v_id}.wav"
    i_entry = f"{prefix}/drums/{i_id}.wav"
    zf.writestr(v_entry, v_wav)
    zf.writestr(i_entry, i_wav)
    zf.writestr(
        f"{prefix}/data.json",
        json.dumps(
            {
                "song": f"Song {uuid}",
                "artist": artist,
                "genre": "rock",
                "stems": [
                    {
                        "id": "s-v",
                        "stemName": "vocals",
                        "tracks": [{"id": v_id, "extension": "wav", "has_bleed": voc_has_bleed}],
                    },
                    {
                        "id": "s-i",
                        "stemName": "drums",
                        "tracks": [{"id": i_id, "extension": "wav", "has_bleed": inst_has_bleed}],
                    },
                ],
            }
        ),
    )
    return {
        "v_entry": v_entry,
        "v_bytes": len(v_wav),
        "v_crc": f"{zf.getinfo(v_entry).CRC:08x}",
        "i_entry": i_entry,
        "i_bytes": len(i_wav),
        "i_crc": f"{zf.getinfo(i_entry).CRC:08x}",
    }


def _add_musdb_song_to_zip(
    zf: zipfile.ZipFile,
    split: str,
    folder_name: str,
    voc: np.ndarray,
    drums: np.ndarray,
    bass: np.ndarray,
    other: np.ndarray,
    mixture: np.ndarray | None = None,
) -> None:
    if mixture is None:
        mixture = (voc + drums + bass + other).astype(np.float32)
    for fname, arr in [
        ("vocals.wav", voc),
        ("drums.wav", drums),
        ("bass.wav", bass),
        ("other.wav", other),
        ("mixture.wav", mixture),
    ]:
        buf = io.BytesIO()
        sf.write(buf, arr, RATE, format="WAV", subtype="PCM_16")
        zf.writestr(f"{split}/{folder_name}/{fname}", buf.getvalue())


def _build_synthetic_cache(root: Path, cfg_data: dict, *, include_zero_vocal: bool = True) -> tuple[Path, dict]:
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
    ]
    if include_zero_vocal:
        specs.append(("musdb18hq_zero_vocal", "artist-z", "musdb18hq_train", "zero_vocal"))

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


class TestExp21(unittest.TestCase):
    def test_01_model_params_seed909_digest_and_cosine_36k_schedule(self):
        cfg, _ = bind()
        seed_all(909, deterministic=True)
        base = Separator(checkpoint_blocks=True)
        seed_all(909, deterministic=True)
        model = SeparatorExp20(checkpoint_blocks=True)

        self.assertEqual(sum(p.numel() for p in model.parameters()), 11662596)
        self.assertEqual(cfg["expected_model_parameters"], 11662596)
        self.assertEqual([k for k, _ in model.named_parameters()], [k for k, _ in base.named_parameters()])
        self.assertEqual(
            model_digest(model),
            "7435ad43ee0c221947b359befcfdd50ed35ad5a5cd1f1484c75be86b5edda557",
        )
        self.assertEqual(model_digest(model), model_digest(base))

        # Verify smooth CosineAnnealingLR T_max=36000 across step 6000 boundary
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36000, eta_min=3e-5)
        lrs_near_6k = []
        for s in range(6005):
            if s in (5999, 6000, 6001):
                lrs_near_6k.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        self.assertGreater(lrs_near_6k[0], lrs_near_6k[1])
        self.assertGreater(lrs_near_6k[1], lrs_near_6k[2])
        expected_6k = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * 6000 / 36000))
        self.assertAlmostEqual(lrs_near_6k[1], expected_6k, places=10)

    def test_02_cache_builder_synthetic_end_to_end(self):
        cfg, _ = bind()
        tmp = Path(mkdtemp(prefix="exp21_test_builder_"))
        try:
            # 1. Acoustic bleed screen unit verification (clean vs zero-lag vs 10ms delayed broadband bleed)
            rng_np = np.random.default_rng(2026)
            n_bleed = RATE * 4
            v_sig = (0.08 * rng_np.standard_normal((2, n_bleed))).astype(np.float32)
            i_clean = (0.12 * rng_np.standard_normal((2, n_bleed))).astype(np.float32)
            clean_m = compute_acoustic_bleed_metrics(v_sig, i_clean, sample_rate=RATE)
            self.assertLess(clean_m["max_lag_abs_corr_max_lr"], 0.05)
            self.assertLess(clean_m["zero_lag_abs_proj"], 0.03)

            i_zero_bleed = (i_clean + 0.25 * v_sig).astype(np.float32)
            zero_m = compute_acoustic_bleed_metrics(v_sig, i_zero_bleed, sample_rate=RATE)
            self.assertGreater(zero_m["zero_lag_abs_proj"], 0.08)
            self.assertGreater(zero_m["max_lag_abs_corr_max_lr"], 0.15)

            delay = int(0.010 * RATE)  # 10 ms = 441 samples
            v_delayed = np.pad(v_sig, ((0, 0), (delay, 0)))[:, :n_bleed]
            i_delay_bleed = (i_clean + 0.35 * v_delayed).astype(np.float32)
            delay_m = compute_acoustic_bleed_metrics(v_sig, i_delay_bleed, sample_rate=RATE)
            self.assertLess(delay_m["zero_lag_abs_proj"], 0.03)
            self.assertGreater(delay_m["max_lag_abs_corr_max_lr"], 0.15)
            self.assertLessEqual(abs(abs(delay_m["best_lag_ms"]) - 10.0), 0.2)

            # 2. Full synthetic multi-dataset zip build
            n_frames = SEGMENT + RATE  # 5 seconds = 220,500 frames
            moises_zip = tmp / "moisesdb.zip"
            musdb_zip = tmp / "musdb18hq.zip"
            exp19_dir = tmp / "exp19_cache"
            out_dir = tmp / "exp21_cache"
            exp19_dir.mkdir(parents=True, exist_ok=True)

            def _rand_stereo(seed_i: int, length: int = n_frames, scale: float = 0.08) -> np.ndarray:
                r = np.random.default_rng(seed_i)
                return (scale * r.standard_normal((length, 2))).astype(np.float32)

            v_strict = _rand_stereo(1, n_frames, 0.06)
            i_strict = _rand_stereo(2, n_frames, 0.10)
            write_song_npy_atomic(exp19_dir / "u-strict-1.npy", v_strict.T, i_strict.T)

            v_st_ok = _rand_stereo(3, n_frames, 0.06)
            i_st_ok = np.vstack([_rand_stereo(4, n_frames, 0.10), np.zeros((4000, 2), dtype=np.float32)])

            v_st_bad = _rand_stereo(5, n_frames, 0.06)
            i_st_bad = np.vstack([_rand_stereo(6, n_frames, 0.10), np.full((2000, 2), 0.05, dtype=np.float32)])

            v_rb_ok = _rand_stereo(7, n_frames, 0.06)
            i_rb_ok = _rand_stereo(8, n_frames, 0.10)

            v_rb_delay = _rand_stereo(9, n_frames, 0.08)
            i_rb_delay = (_rand_stereo(10, n_frames, 0.10) + 0.40 * np.pad(v_rb_delay, ((delay, 0), (0, 0)))[:n_frames]).astype(np.float32)

            v_bwf_bad = _rand_stereo(11, n_frames, 0.06)
            i_bwf_bad = _rand_stereo(12, n_frames, 0.10)

            with zipfile.ZipFile(moises_zip, "w") as mzf:
                m_strict = _add_moises_song_to_zip(mzf, "u-strict-1", "Clean Artist", v_strict, i_strict)
                _add_moises_song_to_zip(mzf, "u-st-ok", "Tail Artist", v_st_ok, i_st_ok)
                _add_moises_song_to_zip(mzf, "u-st-bad", "Tail Artist", v_st_bad, i_st_bad)
                _add_moises_song_to_zip(mzf, "u-rb-ok", "Bleed Artist", v_rb_ok, i_rb_ok, inst_has_bleed=True)
                _add_moises_song_to_zip(mzf, "u-rb-delay", "Bleed Artist", v_rb_delay, i_rb_delay, voc_has_bleed=True)
                _add_moises_song_to_zip(
                    mzf, "u-bwf-bad", "Conflict Artist", v_bwf_bad, i_bwf_bad, voc_bext=100, inst_bext=200
                )

            with zipfile.ZipFile(musdb_zip, "w") as uzf:
                # Good vocal track
                _add_musdb_song_to_zip(
                    uzf, "train", "Good Band - Track One",
                    _rand_stereo(20), _rand_stereo(21, scale=0.04), _rand_stereo(22, scale=0.04), _rand_stereo(23, scale=0.04),
                )
                # Zero-vocal track (has_active_vocals == False)
                _add_musdb_song_to_zip(
                    uzf, "train", "Inst Band - Pure Inst",
                    np.zeros((n_frames, 2), dtype=np.float32),
                    _rand_stereo(24, scale=0.04), _rand_stereo(25, scale=0.04), _rand_stereo(26, scale=0.04),
                )
                # Bad linearity track
                _add_musdb_song_to_zip(
                    uzf, "train", "Corrupt Band - Bad Sum",
                    _rand_stereo(27), _rand_stereo(28, scale=0.04), _rand_stereo(29, scale=0.04), _rand_stereo(30, scale=0.04),
                    mixture=np.zeros((n_frames, 2), dtype=np.float32),
                )
                # Trap test/ track from a blocked artist (must NEVER be read!)
                _add_musdb_song_to_zip(
                    uzf, "test", "Blocked Dev - Forbidden Test",
                    _rand_stereo(31), _rand_stereo(32, scale=0.04), _rand_stereo(33, scale=0.04), _rand_stereo(34, scale=0.04),
                )

            with RestrictedMusdbArchive(musdb_zip) as rma:
                self.assertEqual(len(rma.train_folders), 3)
                with self.assertRaises(ValueError):
                    rma.read("test/Blocked Dev - Forbidden Test/vocals.wav")

            synth_roster = {
                "train": {
                    "u-strict-1": {
                        "uuid": "u-strict-1",
                        "artist_key": "cleanartist",
                        "tracks": [
                            {"wav": m_strict["v_entry"], "stem": "vocals", "bytes": m_strict["v_bytes"], "crc32": m_strict["v_crc"]},
                            {"wav": m_strict["i_entry"], "stem": "drums", "bytes": m_strict["i_bytes"], "crc32": m_strict["i_crc"]},
                        ],
                    }
                },
                "development": {"u-dev-1": {"artist_key": "blockeddev"}},
                "shard_plan": {"frames_by_uuid": {"u-strict-1": n_frames}},
            }
            synth_manifest = {
                "recordings": [
                    {"track_uuid": "u-dev-1", "artist": "Blocked Dev", "artist_identifier": "blockeddev", "current_split": "development", "exclusion_reason": "development_role"},
                    {"track_uuid": "u-strict-1", "artist": "Clean Artist", "artist_identifier": "cleanartist", "current_split": "train", "exclusion_reason": None},
                    {"track_uuid": "u-st-ok", "artist": "Tail Artist", "artist_identifier": "tailartist", "current_split": "unassigned", "exclusion_reason": "recover_silent_tail"},
                    {"track_uuid": "u-st-bad", "artist": "Tail Artist", "artist_identifier": "tailartist", "current_split": "unassigned", "exclusion_reason": "recover_silent_tail"},
                    {"track_uuid": "u-rb-ok", "artist": "Bleed Artist", "artist_identifier": "bleedartist", "current_split": "unassigned", "exclusion_reason": "review_reported_bleed"},
                    {"track_uuid": "u-rb-delay", "artist": "Bleed Artist", "artist_identifier": "bleedartist", "current_split": "unassigned", "exclusion_reason": "review_reported_bleed"},
                    {"track_uuid": "u-bwf-bad", "artist": "Conflict Artist", "artist_identifier": "conflictartist", "current_split": "unassigned", "exclusion_reason": "review_reported_bleed"},
                ]
            }
            synth_elig = {"rows": {"u-st-ok": {"status": "recover_silent_tail"}, "u-st-bad": {"status": "recover_silent_tail"}}}

            cfg_local = copy.deepcopy(cfg)
            report = build_exp21_cache(
                cfg_local,
                output_dir=out_dir,
                moises_zip_override=moises_zip,
                musdb_zip_override=musdb_zip,
                roster_override=synth_roster,
                moises_manifest_override=synth_manifest,
                exp09_elig_override=synth_elig,
                exp19_cache_dir_override=exp19_dir,
                verbose=False,
            )
            self.assertEqual(report["by_source"]["moisesdb_strict"]["songs"], 1)
            self.assertEqual(report["by_source"]["moisesdb_silent_tail"]["songs"], 1)
            self.assertEqual(report["by_source"]["moisesdb_inst_bleed"]["songs"], 1)
            self.assertEqual(report["by_source"]["musdb18hq_train"]["songs"], 2)
            self.assertEqual(report["by_source"]["musdb18hq_train"]["zero_vocal_songs"], 1)
            skip_reasons = {s.get("uuid") or s.get("folder_name"): s["reason"] for s in report["skipped"]}
            self.assertEqual(skip_reasons["u-st-bad"], "audible_tail_mismatch")
            self.assertEqual(skip_reasons["u-bwf-bad"], "bwf_start_conflict")
            self.assertIn("max_lag_corr>", skip_reasons["u-rb-delay"])
            self.assertEqual(skip_reasons["musdb18hq_corrupt_band_bad_sum_9aa8f362" if "musdb18hq_corrupt_band_bad_sum_9aa8f362" in skip_reasons else next(k for k in skip_reasons if "corrupt_band" in k)], "mixture_linearity_exceeded")

            # Idempotent re-run succeeds without error
            report2 = build_exp21_cache(
                cfg_local,
                output_dir=out_dir,
                moises_zip_override=moises_zip,
                musdb_zip_override=musdb_zip,
                roster_override=synth_roster,
                moises_manifest_override=synth_manifest,
                exp09_elig_override=synth_elig,
                exp19_cache_dir_override=exp19_dir,
                verbose=False,
            )
            self.assertEqual(report2["total_songs"], 5)

            # Holdout artist in MUSDB train/ must raise ValueError
            musdb_bad = tmp / "musdb_holdout_leak.zip"
            with zipfile.ZipFile(musdb_bad, "w") as uzf:
                _add_musdb_song_to_zip(
                    uzf, "train", "Blocked Dev - Leaked",
                    _rand_stereo(40), _rand_stereo(41), _rand_stereo(42), _rand_stereo(43),
                )
            with self.assertRaises(ValueError):
                build_exp21_cache(
                    cfg_local,
                    output_dir=tmp / "leak_out",
                    moises_zip_override=moises_zip,
                    musdb_zip_override=musdb_bad,
                    roster_override=synth_roster,
                    moises_manifest_override=synth_manifest,
                    exp09_elig_override=synth_elig,
                    exp19_cache_dir_override=exp19_dir,
                    verbose=False,
                )
        finally:
            rmtree_force(tmp)

    def test_03_sampling_distribution_10000_draws_and_zero_vocal_safety(self):
        cfg, _ = bind()
        cfg_data = dict(cfg["data_exp21"])
        tmp = Path(mkdtemp(prefix="exp21_test_dist_"))
        try:
            cache_dir = tmp / "dist_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            hop = 512
            seg = 2048
            frames = hop * 40
            specs = [
                ("s-a1", "artist-a", "moisesdb_strict", True),
                ("s-a2", "artist-a", "moisesdb_silent_tail", True),
                ("s-a3", "artist-a", "moisesdb_inst_bleed", True),
                ("s-a4", "artist-a", "musdb18hq_train", True),
                ("s-b1", "artist-b", "musdb18hq_train", True),
                ("s-z0", "artist-z", "musdb18hq_train", False),
            ]
            t = np.arange(frames, dtype=np.float64) / RATE
            songs_idx = {}
            for idx, (uuid, artist, src, has_v) in enumerate(specs):
                v_wave = np.zeros(frames, dtype=np.float64)
                if has_v:
                    v_wave[frames // 2 :] = 0.08 * np.sin(2.0 * np.pi * (220.0 + 20 * idx) * t[frames // 2 :])
                i_wave = 0.10 * np.cos(2.0 * np.pi * (110.0 + 10 * idx) * t)
                npy_path = cache_dir / f"{uuid}.npy"
                write_song_npy_atomic(
                    npy_path,
                    np.stack([v_wave, v_wave], axis=0).astype(np.float32),
                    np.stack([i_wave, 0.9 * i_wave], axis=0).astype(np.float32),
                )
                songs_idx[uuid] = compute_song_index_entry_exp21(
                    npy_path,
                    uuid,
                    artist,
                    frames,
                    src,
                    rms_hop_frames=hop,
                    segment_frames=seg,
                    vocal_active_rms_threshold=0.01,
                )
            self.assertFalse(songs_idx["s-z0"]["has_active_vocals"])

            loader = Exp21DataLoader(cache_dir, {"songs": songs_idx}, seed=909, cfg_data=cfg_data, batch_size=4, segment=seg)
            with loader:
                mode_counts: Counter[str] = Counter()
                primary_artists: Counter[str] = Counter()
                paired_active_voc_songs = 0
                paired_active_branch = 0
                cross_active_branch = 0
                zero_vocal_cross_donor = 0
                zero_vocal_paired = 0
                zero_vocal_cross_inst = 0

                for step in range(2500):
                    for item_idx in range(4):
                        mix, voc, inst, meta = loader.sample_item(step, item_idx)
                        mode_counts[meta["sample_mode"]] += 1
                        if meta["sample_mode"] == "pure_inst":
                            primary_artists[meta["inst_artist"]] += 1
                            self.assertEqual(float(np.max(np.abs(voc))), 0.0)
                            self.assertTrue(np.array_equal(mix, inst))
                        elif meta["sample_mode"] == "paired":
                            primary_artists[meta["vocal_artist"]] += 1
                            if meta["vocal_uuid"] == "s-z0":
                                zero_vocal_paired += 1
                                self.assertFalse(meta["vocal_active_branch"])
                            else:
                                paired_active_voc_songs += 1
                                if meta["vocal_active_branch"]:
                                    paired_active_branch += 1
                        else:
                            if meta["vocal_uuid"] == "s-z0":
                                zero_vocal_cross_donor += 1
                            if meta["inst_uuid"] == "s-z0":
                                zero_vocal_cross_inst += 1
                            if meta["vocal_active_branch"]:
                                cross_active_branch += 1

                # Order-independent determinism check
                m1, v1, i1, meta1 = loader.sample_item(37, 2)
                _, summary = loader.batch(12, device=None)
                self.assertIn("musdb=", summary["status_flags"])

            with Exp21DataLoader(cache_dir, {"songs": songs_idx}, seed=909, cfg_data=cfg_data, batch_size=4, segment=seg) as loader2:
                _ = loader2.sample_item(999, 3)
                m2, v2, i2, meta2 = loader2.sample_item(37, 2)
                self.assertTrue(np.array_equal(m1, m2))
                self.assertTrue(np.array_equal(v1, v2))
                self.assertTrue(np.array_equal(i1, i2))
                self.assertEqual(meta1, meta2)

            total = 10000.0
            self.assertAlmostEqual(mode_counts["pure_inst"] / total, 0.05, delta=0.012)
            self.assertAlmostEqual(mode_counts["paired"] / total, 0.475, delta=0.020)
            self.assertAlmostEqual(mode_counts["cross_mix"] / total, 0.475, delta=0.020)
            self.assertEqual(zero_vocal_cross_donor, 0)
            self.assertGreater(zero_vocal_paired, 0)
            self.assertGreater(zero_vocal_cross_inst, 0)
            self.assertAlmostEqual(paired_active_branch / paired_active_voc_songs, 0.75, delta=0.025)
            self.assertAlmostEqual(cross_active_branch / mode_counts["cross_mix"], 0.85, delta=0.025)
            # artist-a has 4 songs (sqrt(4)=2), artist-b (1), artist-z (1) -> artist-a weight = 2/(2+1+1) = 0.5
            non_cross = mode_counts["pure_inst"] + mode_counts["paired"]
            self.assertAlmostEqual(primary_artists["artist-a"] / non_cross, 0.5, delta=0.025)
        finally:
            rmtree_force(tmp)

    def test_04_augmentation_invariants(self):
        cfg, _ = bind()
        cfg_aug = cfg["data_exp21"]

        g_l, g_r = constant_power_pan_gains(1.5)
        self.assertAlmostEqual(0.5 * (g_l * g_l + g_r * g_r), 1.0, places=6)
        self.assertAlmostEqual(20.0 * math.log10(g_l / g_r), 1.5, places=6)

        t = np.arange(44100, dtype=np.float32) / 44100.0
        mono = 0.1 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        stereo_v = np.stack([mono + 0.04 * np.cos(2.0 * np.pi * 330.0 * t), mono - 0.04 * np.cos(2.0 * np.pi * 330.0 * t)], axis=0).astype(np.float32)
        v_ms, ms_meta = apply_vocal_stereo_aug(stereo_v, random.Random(7), {**cfg_aug, "vocal_side_scale_prob": 1.0, "vocal_pan_prob": 0.0})
        self.assertTrue(ms_meta["vocal_side_scaled"])
        self.assertLess(float(np.max(np.abs(0.5 * (stereo_v[0] + stereo_v[1]) - 0.5 * (v_ms[0] + v_ms[1])))), 1e-6)

        hot = np.stack([10.0 * mono, -10.0 * mono], axis=0).astype(np.float32)
        mix_pi, voc_pi, inst_pi, _ = augment_pure_instrumental(hot, random.Random(3), cfg_aug)
        self.assertEqual(float(np.max(np.abs(voc_pi))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(mix_pi))), 0.99 + 1e-6)
        self.assertTrue(np.array_equal(mix_pi, inst_pi))

        mix_s, v_s, i_s, sw = augment_stems(
            stereo_v,
            np.stack([0.1 * mono, 0.5 * mono], axis=0),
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
        self.assertTrue(sw["vocal_channel_swapped"] and sw["vocal_polarity_inverted"])
        self.assertLess(float(np.max(np.abs(mix_s - (v_s + i_s)))), 1e-5)

    def test_05_loss_and_backward_on_mixed_and_zero_vocal_batches(self):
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

                for val in terms.values():
                    self.assertTrue(torch.isfinite(val).item())
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for pname, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, msg=f"Missing grad for {pname}")
                    self.assertTrue(torch.isfinite(p.grad).all().item(), msg=f"Non-finite grad for {pname}")

    def test_06_checkpoint_resume_parity_and_target_steps_extension(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA BF16 required for checkpoint parity GPU test")
        self.assertTrue(should_validate_step(1000, pilot_steps=6000, pilot_every=1000, long_every=2000))
        self.assertTrue(should_validate_step(6000, pilot_steps=6000, pilot_every=1000, long_every=2000))
        self.assertFalse(should_validate_step(7000, pilot_steps=6000, pilot_every=1000, long_every=2000))
        self.assertTrue(should_validate_step(8000, pilot_steps=6000, pilot_every=1000, long_every=2000))

        cfg, _ = bind()
        cfg_aug = cfg["data_exp21"]
        runtime = setup_deterministic_cuda(cfg["seed"])
        tmp = Path(mkdtemp(prefix="exp21_test_ckpt_"))
        try:
            cache_dir, cache_idx = _build_synthetic_cache(tmp, cfg_aug, include_zero_vocal=True)
            record = provenance(cfg, {"synthetic": True}, runtime, "unit_test")
            ckpt_dir = tmp / "run"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            device = torch.device("cuda")

            def _dummy_val(score: float) -> dict:
                macro = {
                    "vocal_sdr_db": score,
                    "instrumental_sdr_db": 14.0,
                    "v_side_sdr_db": 3.0,
                    "i_side_sdr_db": 11.0,
                    "abs_vocal_bleed_coeff": 0.1,
                }
                return {"raw": {"artist_macro": macro}, "ema": {"artist_macro": macro}}

            # Stage 1: uninterrupted 6 steps
            with Exp21DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader, sdpa_kernel(BACKENDS):
                full_run = Experiment21(cfg, record["identity"], device)
                for step_idx in range(6):
                    batch, _ = loader.batch(step_idx, device=device)
                    full_run.update(batch)
                expected_raw = model_digest(full_run.raw.model)
                expected_ema = ema_digest(full_run.ema)
                expected_lr = full_run.raw.optimizer.param_groups[0]["lr"]

            # Stage 2: run 0->2 (pilot cadence 1), commit, then resume 2->6 (long cadence 2, milestone 2 & 6)
            seed_all(cfg["seed"], deterministic=True)
            store = Exp21CheckpointStore(ckpt_dir, record["identity"], milestone_every=2)
            with Exp21DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader1, sdpa_kernel(BACKENDS):
                r1 = Experiment21(cfg, record["identity"], device)
                write_json(ckpt_dir / "run.json", record)
                store.commit(r1.state())
                for step_idx in range(2):
                    batch, _ = loader1.batch(step_idx, device=device)
                    r1.update(batch)
                    if should_validate_step(r1.step, pilot_steps=2, pilot_every=1, long_every=2):
                        r1.record(_dummy_val(1.0 + 0.1 * r1.step))
                        store.commit(r1.state())

            seed_all(cfg["seed"], deterministic=True)
            with Exp21DataLoader(cache_dir, cache_idx, cfg["seed"], cfg_aug, batch_size=4) as loader2, sdpa_kernel(BACKENDS):
                r2 = Experiment21(cfg, record["identity"], device)
                r2.restore(store.recover())
                self.assertEqual(r2.step, 2)
                while r2.step < 6:
                    batch, _ = loader2.batch(r2.step, device=device)
                    r2.update(batch)
                    if should_validate_step(r2.step, pilot_steps=2, pilot_every=1, long_every=2):
                        r2.record(_dummy_val(1.0 + 0.1 * r2.step))
                        store.commit(r2.state())
                        write_live_progress_report(ckpt_dir, cfg, r2.history, 6)

                self.assertEqual(model_digest(r2.raw.model), expected_raw)
                self.assertEqual(ema_digest(r2.ema), expected_ema)
                self.assertAlmostEqual(r2.raw.optimizer.param_groups[0]["lr"], expected_lr, places=12)

            self.assertTrue((ckpt_dir / "latest.pt").is_file())
            self.assertTrue((ckpt_dir / "best_ema.pt").is_file())
            self.assertTrue((ckpt_dir / "checkpoints" / "milestone_step_000002.pt").is_file())
            self.assertTrue((ckpt_dir / "checkpoints" / "milestone_step_000006.pt").is_file())
            self.assertTrue((ckpt_dir / "EXP21_PROGRESS.md").is_file())
            best_ema = torch.load(ckpt_dir / "best_ema.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best_ema["step"], 6)
        finally:
            rmtree_force(tmp)

    def test_07_step6000_pilot_report_vs_exp10_exp20_exp19(self):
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
            macro = artist_macro_exp21(songs)
            return {
                "raw": {"songs": songs, "artist_macro": macro},
                "ema": {"songs": songs, "artist_macro": macro},
            }

        exp10_val = make_val(8.0, 14.0, 2.5, 10.0, 0.15, sparse_inst_sdr=18.5)
        exp19_val = make_val(8.39, 13.70, 2.76, 10.05, 0.145, sparse_inst_sdr=13.2)
        exp20_val = make_val(8.42, 14.20, 2.80, 10.20, 0.140, sparse_inst_sdr=18.8)
        exp21_val = make_val(8.60, 14.40, 2.95, 10.35, 0.135, sparse_inst_sdr=19.1)

        gate_go = evaluate_pilot_gates(exp21_val, exp10_val, dev, gates, True)
        self.assertEqual(gate_go["decision"], "GO")

        tmp = Path(mkdtemp(prefix="exp21_test_rep_"))
        try:
            run_dir = tmp / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            write_json(run_dir / "validation_history.json", [{"step": 6000, "validation": exp21_val}])
            p10 = tmp / "exp10.json"
            p20 = tmp / "exp20.json"
            p19 = tmp / "exp19.json"
            write_json(p10, [{"step": 6000, "validation": exp10_val}])
            write_json(p20, [{"step": 6000, "validation": exp20_val}])
            write_json(p19, [{"step": 6000, "validation": exp19_val}])

            rep = generate_pilot_report(
                run_dir,
                cfg,
                dev,
                exp10_history_path=p10,
                exp20_history_path=p20,
                exp19_history_path=p19,
            )
            self.assertEqual(rep["gate_evaluation"]["decision"], "GO")
            self.assertIsNotNone(rep["comparison_vs_exp20"])
            self.assertIsNotNone(rep["comparison_vs_exp19"])
            md = (run_dir / "EXP21_PILOT_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Step-6,000 vs Exp20", md)
            self.assertIn("Step-6,000 vs Exp19", md)
            self.assertIn(SUNNYSIDEUP_SPARSE_UUID, md)
        finally:
            rmtree_force(tmp)


if __name__ == "__main__":
    unittest.main()
