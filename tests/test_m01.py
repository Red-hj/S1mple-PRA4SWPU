"""Data-free tests of the paired training path and actual unpacked submission."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from data import normalize_image
from engine import loader
from model import UNet
from pack_m01 import build
from utils import load_checkpoint


class DecoderTests(unittest.TestCase):
    def test_shapes_gradient_and_cost(self):
        models = [UNet(decoder=d, init_seed=12345) for d in ("concat", "m01")]
        for key, value in models[0].state_dict().items():
            if key.startswith(("enc", "bridge")):
                self.assertTrue(torch.equal(value, models[1].state_dict()[key]))
        for model, params, macs in zip(models, (487009, 401105), (663224320, 443023360)):
            self.assertEqual(sum(p.numel() for p in model.parameters()), params)
            costs = []

            def count(layer, inputs, out):
                costs.append(out.numel() * layer.weight[0].numel())

            hooks = [m.register_forward_hook(count) for m in model.modules()
                     if isinstance(m, torch.nn.Conv2d)]
            with torch.no_grad():
                model(torch.zeros(1, 1, 128, 128))
            for hook in hooks:
                hook.remove()
            self.assertEqual(sum(costs), macs)
            out = model(torch.randn(2, 1, 16, 24))
            self.assertEqual(tuple(out.shape), (2, 1, 16, 24))
            out.square().mean().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            with self.assertRaises(ValueError):
                model(torch.zeros(1, 1, 9, 16))

    def test_paired_shuffle(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("data", "label"):
                np.save(Path(d, name + ".npy"), np.zeros((9, 8, 8)))
            orders = []
            for decoder in ("concat", "m01"):
                cfg = dict(decoder=decoder, seed=12345, data_dir=d, split_index=8, batch_size=2)
                batches = loader(cfg, "train")
                UNet(decoder=decoder)
                orders.append([list(batches.sampler) for _ in range(2)])
                del batches  # release Windows mmap handles before tempdir cleanup
            self.assertEqual(orders[0], orders[1])
            self.assertNotEqual(*orders[0])

    def test_legacy_and_bad_decoder(self):
        with tempfile.TemporaryDirectory() as d:
            pt = Path(d, "legacy.pt")
            torch.save({"model": UNet().state_dict()}, pt)
            self.assertEqual(load_checkpoint(pt, "torch", "cpu")[0].decoder, "concat")
            with self.assertRaisesRegex(ValueError, "decoder"):
                UNet(decoder="other")
            torch.save({"model": UNet().state_dict(), "config": {"decoder": "m01"}}, pt)
            with self.assertRaises(RuntimeError):
                load_checkpoint(pt, "torch", "cpu")

    def test_frozen_zip(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            model = UNet(decoder="m01", init_seed=12345).eval()
            pt, report, archive = tmp / "best.pt", tmp / "summary.json", tmp / "candidate.zip"
            torch.save(dict(model=model.state_dict(), config=dict(decoder="m01", split_index=1280)), pt)
            info = dict(checkpoint_sha256="wrong", input_mode="submission-float32", decoder="m01", grid=[0.5],
                        candidate=dict(threshold=0.5), start=1280, stop_exclusive=1600, batch=16, seed=12345)
            report.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                build(pt, report, archive)
            info["checkpoint_sha256"] = hashlib.sha256(pt.read_bytes()).hexdigest()
            report.write_text(json.dumps(info))
            build(pt, report, archive)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {"requirements.txt", "submission/main.py",
                                 "submission/data.py", "submission/model.py", "submission/ops.py",
                                 "submission/weights/model.pt"})
                z.extractall(tmp)
            images = np.random.default_rng(42).normal(size=(17, 16, 24)).astype("f4")
            images[-1] = 0
            np.save(tmp / "input.npy", images)
            code = ("import sys; sys.path.insert(0, 'submission'); import main; "
                    "main.main('input.npy','output.npy','cpu'); print('RETURNED')")
            run = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp,
                                 capture_output=True, text=True, timeout=90)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("RETURNED", run.stdout.splitlines())
            result = np.load(tmp / "output.npy", allow_pickle=False)
            self.assertEqual(result.dtype, np.uint8)
            x = torch.from_numpy(np.stack([normalize_image(a) for a in images])[:, None])
            with torch.inference_mode():
                ref = torch.cat([model(batch) for batch in x.split(16)]).sigmoid()[:, 0] > 0.5
            np.testing.assert_array_equal(result, ref.numpy())
            self.assertFalse(result[-1].any())
