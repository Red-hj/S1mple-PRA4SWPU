"""Q01: fixed-weight threshold sweep on the public validation split only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import PUBLIC_ARRAYS, SeismicDataset, normalize_image, inspect_data
from utils import BinaryMetrics, load_checkpoint, metadata, seed_everything, write_json

GRID = tuple(i / 100 for i in range(20, 71))
SPLIT, BATCH, SEED = 1280, 16, 12345
BASE = GRID.index(0.50)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def counts_by_image(prob, target, grid=GRID):
    """Return [image, threshold, (TP, FP, FN, TN)] without a 4-D mask grid."""
    check(prob.shape == target.shape and prob.ndim == 3 and prob.size > 0, "expected matching NHW")
    check(np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1,
          "invalid probability")
    check(np.isin(target, (0, 1)).all(), "non-binary target")
    y = target.astype(bool, copy=False)
    pos = y.sum(axis=(1, 2))
    neg = y.shape[1] * y.shape[2] - pos
    out = np.empty((len(y), len(grid), 4), dtype=np.int64)
    for j, t in enumerate(grid):
        mask = prob > np.float32(t)
        tp = (mask & y).sum(axis=(1, 2))
        fp = mask.sum(axis=(1, 2)) - tp
        out[:, j] = np.stack((tp, fp, pos - tp, neg - fp), axis=1)
    return out


def score(c):
    tp, fp, fn, tn = map(int, c)
    den = 2 * tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                dice=2 * tp / den if den else 1.0,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0)


def verify(counts, reference, grid=GRID):
    for t, row in reference.compute().items():
        actual = score(counts[grid.index(float(t))])
        check(all(actual[k] == row[k] for k in actual), f"metric mismatch at {t}")


def self_test():
    # Exact equality must be negative, including float32 representations of 0.4.
    p = np.array([[[0.4, 0.5, 0.9, 0.1]], [[0.0, 0.8, 1.0, 0.5]]], dtype="f4")
    y = np.array([[[1, 1, 1, 0]], [[0, 0, 1, 0]]], dtype="f4")
    counts = counts_by_image(p, y)
    ref = BinaryMetrics(GRID)
    ref.update(torch.from_numpy(p), torch.from_numpy(y))
    verify(counts.sum(0), ref)
    check(counts[:, BASE].sum(0).tolist() == [2, 1, 2, 3], "strict threshold")
    check(score([0, 0, 0, 8])["dice"] == 1.0, "empty mask policy")
    check(score([0, 1, 0, 7])["dice"] == 0.0, "false positive on empty image")
    check(select(np.zeros((len(GRID), 4), dtype=np.int64)) == BASE, "tie break")
    rows, report = summarize(np.tile(counts, (4, 1, 1)))
    check(len(rows) == 51 and report["candidate"]["threshold"] == 0.39, "ranking")
    check(report["out_of_fold"]["dice"] == 0.8, "held-out pooling")
    # The first fold prefers a higher threshold than the three other folds.
    # Selecting on the evaluation fold itself would give an optimistic result.
    mixed = counts_by_image(
        np.array([[[0.9, 0.6]]] * 2 + [[[0.4, 0.1]]] * 6, dtype="f4"),
        np.array([[[1, 0]]] * 8, dtype="f4"),
    )
    _, report = summarize(mixed)
    check(report["folds"][0]["threshold"] == 0.39, "held fold used for selection")
    check(report["folds"][0]["held_dice"] == 2 / 3, "held fold score")
    print("Q01_SELF_TEST=passed", flush=True)


def select(total, grid=GRID):
    base = grid.index(0.5)
    # Max pooled Dice. Exact ties prefer the threshold closest to the template.
    return max(range(len(grid)), key=lambda i: (score(total[i])["dice"], -abs(i - base)))


def summarize(counts, grid=GRID):
    base = grid.index(0.5)
    check(len(counts) >= 4, "four validation folds require at least four images")
    total = counts.sum(0)
    pick = select(total, grid)
    positives = counts[:, base, 0] + counts[:, base, 2]
    sparse = np.argsort(positives, kind="stable")[:len(counts) // 4]
    thin = counts[sparse].sum(0)
    rows = []
    for i, t in enumerate(grid):
        subset = score(thin[i])
        rows.append(dict(threshold=t, **score(total[i]), sparse_dice=subset["dice"],
                         sparse_recall=subset["recall"]))
    held = np.zeros(4, dtype=np.int64)
    folds = []
    for ids in np.array_split(np.arange(len(counts)), 4):
        test = counts[ids].sum(0)
        j = select(total - test, grid)
        held += test[j]
        folds.append(dict(start=SPLIT + int(ids[0]), stop_exclusive=SPLIT + int(ids[-1]) + 1,
                          threshold=grid[j], held_dice=score(test[j])["dice"],
                          baseline_dice=score(test[base])["dice"]))
    report = dict(baseline=rows[base], at_040=rows[grid.index(0.4)], candidate=rows[pick],
                  neighbors=rows[max(0, pick - 1):pick + 2], boundary=pick in (0, len(grid) - 1),
                  folds=folds, out_of_fold=score(held),
                  oof_dice_delta=score(held)["dice"] - rows[base]["dice"],
                  sparse_indices=(sparse + SPLIT).tolist())
    return rows, report


def load_inputs(checkpoint, device):
    ds = SeismicDataset("data", "val", SPLIT)
    check(ds.data.shape == (1600, 128, 128) and len(ds) == 320, "unexpected dataset")
    files = inspect_data("data", filenames=tuple(PUBLIC_ARRAYS))
    for name, (_, expected) in PUBLIC_ARRAYS.items():
        check(files[name]["sha256"] == expected, f"public file differs: {name}")
    model, ckpt = load_checkpoint(checkpoint, "torch", device)
    check(ckpt["config"]["split_index"] == SPLIT, "different training split")
    check(all(torch.isfinite(p).all().item() for p in model.parameters()), "invalid weights")
    info = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                decoder=model.decoder,
                epoch=ckpt.get("epoch"), parameters=sum(p.numel() for p in model.parameters()),
                start=ds.start, stop_exclusive=ds.stop, files=files)
    return ds, model, info


@torch.inference_mode()
def run(args):
    if args.preflight:
        _, _, info = load_inputs(args.checkpoint, torch.device("cpu"))
        print(json.dumps(info, indent=2))
        print("Q01_PREFLIGHT=passed")
        return
    if not args.local_device:
        check(torch.cuda.is_available() and torch.version.hip, "run on an allocated DCU")
    seed_everything(SEED, 4)
    device = torch.device(args.local_device or "cuda")
    ds, model, info = load_inputs(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=False)
    grid = tuple(i / 100 for i in range(1, 71)) if args.wide else GRID
    chunks = []
    ref = BinaryMetrics()
    for lo in range(ds.start, ds.stop, BATCH):
        hi = min(lo + BATCH, ds.stop)
        images = ds.data[lo:hi]
        if not args.native:
            images = images.astype(np.float32)
        x = np.stack([normalize_image(a) for a in images])[:, None]
        y = np.array(ds.labels[lo:hi], dtype=np.float32, copy=True)
        logits = model(torch.from_numpy(x).to(device))
        check(torch.isfinite(logits).all().item(), "non-finite logits")
        p = logits.sigmoid()[:, 0].cpu()
        ref.update(p, torch.from_numpy(y))
        chunks.append(counts_by_image(p.numpy(), y, grid))
    counts = np.concatenate(chunks)
    check(len(counts) == 320, "incomplete validation")
    verify(counts.sum(0), ref, grid)
    rows, report = summarize(counts, grid)
    with (args.out / "thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.update(info, grid=grid, seed=SEED, batch=BATCH, environment=metadata(device),
                  platform="local" if args.local_device else "dcu",
                  input_mode="native" if args.native else "submission-float32")
    write_json(args.out / "summary.json", report)
    for key in ("baseline", "at_040", "candidate", "out_of_fold", "oof_dice_delta"):
        print(key, report[key])
    print("Q01_JOB=passed", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--preflight", action="store_true", help="check files without inference")
    parser.add_argument("--native", action="store_true", help="use original validation dtype")
    parser.add_argument("--wide", action="store_true", help="Scan 0.01 to 0.70 for boundary diagnosis")
    parser.add_argument("--local-device", choices=("cpu", "cuda"),
                        help="Development validation only. Default requires a DCU.")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/baseline.pt"))
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    self_test()
    if not opts.self_test:
        if opts.out is None and not opts.preflight:
            parser.error("--out is required for validation")
        run(opts)
