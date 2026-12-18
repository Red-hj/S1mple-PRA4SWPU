"""Q03 offline diagnostics. No model loading. See q03.md for inputs and scope."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def read_mask(path):
    x = np.load(path, allow_pickle=False)
    if x.shape != (320, 128, 128) or x.dtype != np.uint8 or x.max() > 1:
        raise ValueError(f"Invalid mask: {path}")
    return x.astype(bool)


def counts(x):
    return x.sum(axis=(1, 2))


def dice(parts):
    return 2 * parts[..., 0] / (parts[..., 1] + parts[..., 2])


def compare(strong, weak, truth):
    if np.any(strong & ~weak) or np.any(counts(truth) == 0):
        raise ValueError("Expected nested masks and nonempty public ground truth")
    components, seeded, distances = [], [], []
    for h, w, t in zip(strong, weak, truth):
        ids, number = ndi.label(w, structure=np.ones((3, 3), dtype=bool))
        components.append(w & (np.bincount(ids.ravel())[ids] > 8))
        seeded.append(w & (np.bincount(ids[h], minlength=number + 1)[ids] > 0))
        distances.append(ndi.distance_transform_cdt(~t, metric="chessboard"))
    distances = np.stack(distances)
    added = weak & ~strong
    near = (1, 2, 3, 5, 9, 129)
    print("added TP, FP and FP distance bins", (added & truth).sum(),
          (added & ~truth).sum(), np.histogram(distances[added & ~truth], near)[0])
    masks = {"E00": strong, "Q01": weak, "area>8": np.stack(components),
             "seeded": np.stack(seeded)}
    grown = strong.copy()
    for i in range(1, 9):
        grown = weak & ndi.maximum_filter(grown, size=(1, 3, 3), mode="constant")
        if i in (1, 2, 4, 8):
            masks[f"grow{i}"] = grown
    for height in (4, 8, 16):
        for width in sorted({0, 1, 2, 4, height}):
            size = (1, 2 * height + 1, 2 * width + 1)
            masks[f"box{size[1]}x{size[2]}"] = weak & ndi.maximum_filter(
                strong, size=size, mode="constant")
    sparse = np.argsort(counts(truth), kind="stable")[:80]
    blocks = np.array_split(np.arange(320), 4)
    parts = {name: np.column_stack((counts(m & truth), counts(m), counts(truth)))
             for name, m in masks.items()}
    ref = parts["Q01"]
    worse = dice(ref) < dice(parts["E00"])
    print("Q01 declines vs E00, new TP & FP there", worse.sum(),
          (added[worse] & truth[worse]).sum(), (added[worse] & ~truth[worse]).sum())
    print("method TP FP FN Dice sparse_Dice up down block1 block2 block3 block4")
    for name, values in parts.items():
        tp, pred, pos = values.sum(0)
        delta = dice(values) - dice(ref)
        print(name, tp, pred-tp, pos-tp, f"{dice(values.sum(0)):.6f}",
              f"{dice(values[sparse].sum(0)):.6f}", (delta > 0).sum(), (delta < 0).sum(),
              *(f"{dice(values[k].sum(0)):.6f}" for k in blocks))
    for name in ("seeded", "box17x17"):
        removed = weak & ~masks[name]
        print(name, "removed TP and FP, rows use zero-based dataset indices")
        for index in (1283, 1323, 1570, 1416, 1571, 1299, 1536, 1550):
            i = index - 1280
            print(index, (removed[i] & truth[i]).sum(), (removed[i] & ~truth[i]).sum(),
                  f"{dice(ref[i]):.6f}", f"{dice(parts[name][i]):.6f}")
        print("uint8 array sha256", hashlib.sha256(masks[name].astype("u1").tobytes()).hexdigest())
    return masks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("e00", type=Path)
    parser.add_argument("q01", type=Path)
    parser.add_argument("--labels", type=Path, default=Path("data/label.npy"))
    parser.add_argument("--q03", type=Path, help="optional DCU output for the 17x17 rule")
    args = parser.parse_args()
    labels = np.load(args.labels, mmap_mode="r", allow_pickle=False)[1280:1600]
    if labels.shape != (320, 128, 128) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid validation labels")
    result = compare(read_mask(args.e00), read_mask(args.q01), labels.astype(bool))
    if args.q03 is not None:
        np.testing.assert_array_equal(read_mask(args.q03), result["box17x17"])
        print("DCU output matches the offline rule")
