"""Issue CNN scores separately from LightGBM's native runtime on this host."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
import cnn


def main(directory, modes=("post", "paired")):
    torch.set_num_threads(2)
    radar = np.load(directory/"radar.npy", allow_pickle=False)
    for mode in modes:
        model, metadata = cnn.load_checkpoint(PROJECT/"cnn"/mode/"checkpoint.pt")
        np.save(directory/f"cnn_{mode}.npy", cnn.predict_array(radar, model, metadata))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("post", "paired"))
    args = parser.parse_args()
    main(args.directory, (args.mode,) if args.mode else ("post", "paired"))
