"""Freeze a validated checkpoint and its own Q01 threshold in a custom ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from package_submission import package

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from utils import load_checkpoint


def build(checkpoint, summary, output):
    report = json.loads(summary.read_text(encoding="utf-8"))
    if report["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError("Threshold scan belongs to a different checkpoint")
    model, state = load_checkpoint(checkpoint, "torch", "cpu")
    if (report["decoder"] != model.decoder or report["input_mode"] != "submission-float32"
            or (report["start"], report["stop_exclusive"]) != (1280, 1600)
            or report["batch"] != 16 or report["seed"] != 12345
            or state["config"]["split_index"] != 1280):
        raise ValueError("Incompatible validation configuration")
    threshold = report["candidate"]["threshold"]
    if threshold not in [i / 100 for i in range(1, 71)] or threshold not in report["grid"]:
        raise ValueError("Invalid threshold")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)
        sub = source / "submission"
        (sub / "weights").mkdir(parents=True)
        (source / "requirements.txt").touch()
        for module in ("data.py", "model.py", "ops.py"):
            shutil.copyfile(ROOT / "src" / module, sub / module)
        shutil.copyfile(ROOT / "scripts/m01_entry.py", sub / "main.py")
        torch.save(dict(model=model.state_dict(), decoder=model.decoder, threshold=threshold),
                   sub / "weights/model.pt")
        package(source, output)
    print(f"{model.decoder} threshold={threshold} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "summary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(**vars(parser.parse_args()))
