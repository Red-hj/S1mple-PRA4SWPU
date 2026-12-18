"""Standalone inference for a frozen decoder, weights and threshold."""
from pathlib import Path
import random

import numpy as np
import torch

from data import normalize_image
from model import UNet

BATCH_SIZE = 16
SEED = 12345


def main(input_path, output_path, device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    state = torch.load(Path(__file__).parent / "weights/model.pt",
                       map_location="cpu", weights_only=True)
    model = UNet(decoder=state["decoder"])
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    images = np.load(input_path, allow_pickle=False)
    masks = np.empty(images.shape, dtype=np.uint8)
    with torch.inference_mode():
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE]
            x = np.stack([normalize_image(a) for a in batch])[:, None]
            prob = model(torch.from_numpy(x).to(device)).sigmoid()
            masks[start:start + len(batch)] = (
                (prob[:, 0] > state["threshold"]).to("cpu", dtype=torch.uint8).numpy()
            )
    with open(output_path, "wb") as stream:
        np.save(stream, masks, allow_pickle=False)
