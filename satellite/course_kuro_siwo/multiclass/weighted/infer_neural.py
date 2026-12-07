"""Run the frozen paired CNNs separately from the LightGBM runtime."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from multiclass.train import CLASSES, ThreeClassUNet, cnn, new_flood_scores


def score_three_class(x, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    metadata = state["metadata"]
    if (metadata["classes"] != list(CLASSES) or metadata["format_version"] != 1
            or metadata["arm"] != "paired" or metadata["bands"] != list(cnn.BANDS)):
        raise ValueError(f"Incompatible three-class checkpoint: {checkpoint}.")
    model = ThreeClassUNet().to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"])
    return new_flood_scores(model, cnn.prepared(x, metadata))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    radar = np.load(args.scratch / "radar.npy", allow_pickle=False)
    for name, checkpoint in (
        ("cnn_three_class", ROOT / "multiclass/model/checkpoint.pt"),
        ("cnn_weighted", ROOT / "multiclass/weighted/model/checkpoint.pt"),
    ):
        np.save(args.scratch / f"{name}.npy", score_three_class(radar, checkpoint))
    binary, metadata = cnn.load_checkpoint(ROOT / "cnn/paired/checkpoint.pt")
    np.save(args.scratch / "cnn_paired.npy", cnn.predict_array(radar, binary, metadata))
