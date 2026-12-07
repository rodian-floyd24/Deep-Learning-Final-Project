"""Score both frozen paired CNNs in a process separate from LightGBM."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from train import CLASSES, ROOT, ThreeClassUNet, cnn, new_flood_scores


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--include-binary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x = np.load(args.scratch / "radar.npy", allow_pickle=False)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    metadata = state["metadata"]
    if (metadata["classes"] != list(CLASSES) or metadata["format_version"] != 1
            or metadata["arm"] != "paired" or metadata["bands"] != list(cnn.BANDS)):
        raise ValueError("Incompatible three-class CNN checkpoint.")
    model = ThreeClassUNet().to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"])
    np.save(args.scratch / "cnn_three_class.npy", new_flood_scores(model, cnn.prepared(x, metadata)))
    if args.include_binary:
        binary, binary_metadata = cnn.load_checkpoint(ROOT / "cnn/paired/checkpoint.pt")
        np.save(args.scratch / "cnn_paired.npy", cnn.predict_array(x, binary, binary_metadata))
