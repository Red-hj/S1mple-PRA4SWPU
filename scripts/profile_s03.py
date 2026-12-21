"""Diagnostic only. Keeps official entry and end-to-end benchmark unchanged."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import random
import sys
import zipfile


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--submission", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--mode", choices=["reference", "profile"], required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    mask_path = a.out / (a.mode + "-mask.npy")
    json_path = a.out / (a.mode + ".json")
    if mask_path.exists() or json_path.exists():
        raise FileExistsError("Use a new result directory")
    with zipfile.ZipFile(a.archive) as z:
        members = [n for n in z.namelist() if n.startswith("submission/") and not n.endswith("/")]
        if not members or any((a.submission / n.split("/", 1)[1]).read_bytes() != z.read(n) for n in members):
            raise ValueError("Submission differs from archived S01")
    sys.path.insert(0, str(a.submission.resolve()))

    stages = defaultdict(list)
    @contextmanager
    def timer(key):
        start = perf_counter()
        try:
            yield
        finally:
            stages[key].append((perf_counter() - start) * 1000)

    device_samples = defaultdict(list)
    diagnostic = {}
    def stage(name, fn):
        if a.device == "cpu":
            with timer(name + "_host"):
                return fn()
        # Timing events record on the model's current accelerator stream.
        # Synchronization and pageable transfer overhead are included in host wall.
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        with timer(name + "_host"):
            start.record(torch.cuda.current_stream(a.device))
            result = fn()
            stop.record(torch.cuda.current_stream(a.device))
            stop.synchronize()
        device_samples[name].append(start.elapsed_time(stop))
        return result

    run_start = perf_counter()
    if a.mode == "reference":
        from main import main as run
        run(str(a.data), str(mask_path), a.device)
    else:
        with timer("runtime_imports"):
            import numpy as np
            import torch
            from data import normalize_image
            from utils import load_checkpoint
            from main import BATCH_SIZE, SEED
        gpu = a.device != "cpu"
        if gpu:
            with timer("accelerator_init"):
                torch.cuda.init()
                torch.cuda.reset_peak_memory_stats(a.device)
        def sync():
            if gpu:
                torch.cuda.synchronize(a.device)

        with timer("input_read"):
            images = np.load(a.data, allow_pickle=False)
        with timer("seed_and_model_load"):
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            model, _ = load_checkpoint(a.submission / "weights/model.pt", "torch", a.device)
            sync()
        diagnostic.update(input_shape=list(images.shape), batch_size=BATCH_SIZE,
                          last_batch_size=((len(images)-1) % BATCH_SIZE + 1) if len(images) else 0)
        with timer("mask_allocation"):
            masks = np.empty(images.shape, dtype=np.uint8)
        with torch.inference_mode():
            for offset in range(0, len(images), BATCH_SIZE):
                batch = images[offset:offset + BATCH_SIZE]
                with timer("normalization"):
                    x = np.stack([normalize_image(image) for image in batch])[:, None]
                input_tensor = stage("h2d", lambda: torch.from_numpy(x).to(a.device))
                probabilities = stage("forward_sigmoid", lambda: model(input_tensor).sigmoid())
                host_mask = stage("threshold_d2h", lambda: (probabilities[:, 0] > 0.25).to("cpu", dtype=torch.uint8))
                with timer("cpu_mask_store"):
                    masks[offset:offset + len(batch)] = host_mask.numpy()
        if gpu:
            diagnostic.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(a.device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(a.device))
        with timer("mask_write"):
            np.save(mask_path, masks, allow_pickle=False)
    elapsed = perf_counter() - run_start
    summary = {"mode": a.mode, "device": a.device,
               "gpu_synchronized_diagnostic": a.mode == "profile" and a.device != "cpu",
               "entry_seconds_excludes_process_start_and_exit": elapsed,
               "mask_sha256": sha256(mask_path.read_bytes()).hexdigest(),
               "diagnostic": diagnostic,
               "cuda_event_ms": {k: {"total": sum(v), "count": len(v), "first": v[0], "samples": v} for k,v in device_samples.items()},
               "stages_ms": {k: {"total": sum(v), "count": len(v), "first": v[0]}
                             for k,v in stages.items()}}
    with json_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
