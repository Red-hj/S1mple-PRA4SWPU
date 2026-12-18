"""Run our own freshly built candidate in isolated processes. Never run untrusted ZIPs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np


CHILD = """
import sys
sys.path.insert(0, 'submission')
from main import main
main(sys.argv[1], sys.argv[2], sys.argv[3])
print('MAIN_RETURNED', flush=True)
"""


def invoke(work, images, device):
    np.save(work / "input.npy", images, allow_pickle=False)
    output = work / "output.npy"
    output.unlink(missing_ok=True)
    args = [sys.executable, "-I", "-c", CHILD, "input.npy", output.name, device]
    start = time.perf_counter()
    proc = subprocess.run(args, cwd=work, capture_output=True, timeout=210)
    elapsed = time.perf_counter() - start
    if proc.returncode or b"MAIN_RETURNED" not in proc.stdout.splitlines():
        raise RuntimeError(f"main failed: {proc.returncode}, {proc.stderr[-1000:]!r}")
    masks = np.load(output, allow_pickle=False)
    if masks.dtype != np.uint8 or masks.shape != images.shape or masks.max() > 1:
        raise ValueError("Expected NHW uint8 binary masks")
    return masks, elapsed


def check(archive, summary, device, timing):
    report = json.loads(summary.read_text(encoding="utf-8"))
    expected = report["candidate"]
    inputs = np.load("data/data.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load("data/label.npy", mmap_mode="r", allow_pickle=False)[1280:].astype(bool)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        with zipfile.ZipFile(archive) as z:
            z.extractall(work)
        masks, _ = invoke(work, inputs[1280:].astype("f4"), device)
        tp = int(np.count_nonzero(masks & labels))
        counts = dict(tp=tp, fp=int(masks.sum()) - tp, fn=int(labels.sum()) - tp)
        if any(value != expected[k] for k, value in counts.items()):
            raise ValueError(f"Packaged output differs from scan: {counts} vs {expected}")
        result = dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                      **counts, decoder=report["decoder"], platform=report["platform"],
                      threshold=expected["threshold"], dice=expected["dice"],
                      validation_sha256=hashlib.sha256(masks.tobytes()).hexdigest())
        if timing:
            batch = inputs[:400].astype("f4")
            times = []
            for i in range(3):
                masks, elapsed = invoke(work, batch, device)
                digest = hashlib.sha256(masks.tobytes()).hexdigest()
                if i and digest != result["timing_mask_sha256"]:
                    raise ValueError("Output changed between processes")
                result["timing_mask_sha256"] = digest
                times.append(elapsed)
            result.update(seconds=times, mean_seconds=sum(times) / len(times))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--timing", action="store_true", help="Also run three fresh processes on 400 public images")
    args = parser.parse_args()
    print(json.dumps(check(**vars(args)), indent=2))
