"""Run exactly two Exp11 updates and replay the second in a new CUDA process."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import pickle
import sys
from time import perf_counter

import torch
from torch.nn.attention import sdpa_kernel

PREFLIGHT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFLIGHT.parents[1]))

from checkpoint import Store, file_hash, read_json, write_json
from data import ARCHIVE, RestrictedArchive, Shard
from remix import RemixSource
from train_exp11 import BACKENDS, Experiment, bind, memory, open_state, provenance, setup

UPDATES = (0, 1)
CUDA = torch.device("cuda")


def fingerprint(value):
    digest = sha256()

    def update(x):
        if isinstance(x, torch.Tensor):
            update((str(x.dtype), tuple(x.shape)))
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            update(("dict", len(x)))
            for key in sorted(x):
                update(key)
                update(x[key])
        elif isinstance(x, (list, tuple)):
            digest.update(pickle.dumps((type(x).__name__, len(x))))
            for item in x:
                update(item)
        else:
            digest.update(pickle.dumps(x))

    update(value)
    return digest.hexdigest()


def state_fingerprints(run):
    return {key: fingerprint(value) for key, value in run.state().items()}


@contextmanager
def sample_audio(out, roster, seed, updates):
    sampler = RemixSource(ARCHIVE, out, roster, seed)
    crops = [crop for update in updates for crop in sampler.address(update)[1]]
    keys = {key for c in crops for key in (c.vocal_uuid, c.instrumental_uuid)}
    records = {k: roster["train"][k] for k in sorted(keys)}
    payload = sum(16 * sampler.frames[k][0] + 256 for k in records)
    transient = max(48 * sampler.frames[k][0] + 8192 + max(t["bytes"] for t in row["tracks"])
                    for k, row in records.items())
    with ExitStack() as stack:
        archive = stack.enter_context(RestrictedArchive(ARCHIVE, records))
        shard = stack.enter_context(Shard(out, payload + transient))
        for k, song in records.items():
            staged = shard.stage(archive, song)
            if staged["frames"] != sampler.frames[k][0]:
                raise ValueError(f"Reference frame count changed for {k}")
        sampler.readers = {k: stack.enter_context(shard.reader(k)) for k in records}
        yield sampler


def step(run, sampler, update):
    if run.step != update:
        raise ValueError("Optimizer counter does not match the requested preflight address")
    group, crops, mixtures, vocals, instruments = sampler.arrays(run.step)
    hashes = {name: sha256(x.tobytes()).hexdigest()
              for name, x in (("mixture", mixtures), ("vocals", vocals), ("instrumentals", instruments))}
    batch = tuple(torch.from_numpy(x).to(CUDA) for x in (mixtures, vocals))
    metrics = run.update(batch)
    return {"group": group, "crops": [asdict(c) for c in crops], "audio_sha256": hashes, "metrics": metrics}


def run_reference(out, config, roster, seed, record):
    out.mkdir(exist_ok=False)
    write_json(out / "run.json", record)
    run = Experiment(config, record["identity"], CUDA)
    with Store(out, record["identity"], 1000, 2) as store, sdpa_kernel(BACKENDS):
        with sample_audio(out, roster, seed, UPDATES) as audio:
            first = step(run, audio, 0)
            # The test runs before a real validation boundary. History is empty.
            saved = state_fingerprints(run)
            store.commit(run.state())
            path, metadata = store.checked_path(store.bundle(1))
            if file_hash(out / "latest.pt") != metadata["sha256"]:
                raise ValueError("Atomic alias differs from the numbered checkpoint")
            second = step(run, audio, 1)
            if {c["remixed"] for c in second["crops"]} != {True, False}:
                raise ValueError("This replay did not exercise both sample branches")
            final = state_fingerprints(run)
    write_json(out / "expected.json", {
        "saved": saved, "final": final, "first": first, "second": second,
        "checkpoint": metadata, "checkpoint_bytes": path.stat().st_size, "memory": memory(),
    })
    print(f"Saved numbered checkpoint {path}. Uninterrupted trajectory reached update 2.", flush=True)


def run_resume(out, config, roster, seed, record):
    expected = read_json(out / "expected.json")
    run = Experiment(config, record["identity"], CUDA)
    with Store(out, record["identity"], 1000, 2) as store, sdpa_kernel(BACKENDS):
        path, metadata = store.checked_path(store.bundle(1))
        if metadata != expected["checkpoint"]:
            raise ValueError("Numbered checkpoint provenance changed between processes")
        state = open_state(store, record, run, resume=True)
        run.restore(state)
        del state
        actual_saved = state_fingerprints(run)
        if actual_saved != expected["saved"]:
            raise AssertionError(f"NN/optimizer/scheduler/EMA/RNG restore differs: "
                                 f"{[k for k in actual_saved if actual_saved[k] != expected['saved'][k]]}")
        with sample_audio(out, roster, seed, (1,)) as audio:
            replayed = step(run, audio, 1)
        actual_final = state_fingerprints(run)
        if actual_final != expected["final"] or replayed != expected["second"]:
            raise AssertionError(f"Exact update replay differs: "
                                 f"{[k for k in actual_final if actual_final[k] != expected['final'][k]]}")
        if file_hash(path) != metadata["sha256"] or file_hash(out / "latest.pt") != metadata["sha256"]:
            raise ValueError("Numbered checkpoint or rebuilt alias changed during resume")
        if any(store.numbered.glob(".checkpoint-*")):
            raise ValueError("An unpublished checkpoint staging directory remains")
    write_json(out / "result.json", {
        "status": "PASS", "separate_resume_process": True, "optimizer_calls_including_replay": 3,
        "compared_states": list(actual_saved), "actual_saved": actual_saved, "actual_final": actual_final,
        "replayed": replayed, "checkpoint": metadata, "checkpoint_bytes": path.stat().st_size,
        "reference_memory": expected["memory"], "resume_memory": memory(),
        "pilot_started": False, "runtime": record["runtime"],
    })
    print("PASS: restored and replayed Raw, EMA, optimizer, scheduler, RNG, crops, tensors and losses bitwise.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("write", "resume"))
    parser.add_argument("--probe", required=True, choices=("resume_a", "resume_b"))
    args = parser.parse_args()
    started = perf_counter()
    config, roster = bind()
    seed = config["exp09_settings"]["seed"]
    runtime = setup(seed)
    record = provenance(config, {}, runtime, "disposable-preflight")
    action = run_reference if args.phase == "write" else run_resume
    action(PREFLIGHT / args.probe, config, roster, seed, record)
    print(f"Elapsed seconds: {perf_counter() - started:.2f}", flush=True)


if __name__ == "__main__":
    main()
