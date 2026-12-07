"""Train architecture-matched CNNs for newly flooded pixels on Kuro Siwo."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from course_flood_mapping import cnn as course_cnn

BANDS = ("pre_vv", "pre_vh", "post_vv", "post_vh")
ARMS = ("post", "paired")
FOLD = 4
SEED = 2026
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.003
MIN_LEARNING_RATE = 0.0006


class FloodUNet(nn.Module):
    """Course U-Net with a lossless input fold for practical CPU training."""

    def __init__(self) -> None:
        super().__init__()
        block = course_cnn.ConvBlock
        self.encode_full = block(len(BANDS) * FOLD**2, 8)
        self.encode_half = block(8, 16)
        self.bridge = block(16, 32)
        self.decode_half = block(48, 16)
        self.decode_full = block(24, 8)
        self.output = nn.Conv2d(8, FOLD**2, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        full = self.encode_full(F.pixel_unshuffle(image, FOLD))
        half = self.encode_half(F.max_pool2d(full, 2))
        bridge = self.bridge(F.max_pool2d(half, 2))
        up_half = F.interpolate(bridge, size=half.shape[-2:], mode="nearest")
        up_half = self.decode_half(torch.cat((up_half, half), dim=1))
        up_full = F.interpolate(up_half, size=full.shape[-2:], mode="nearest")
        up_full = self.decode_full(torch.cat((up_full, full), dim=1))
        return F.pixel_shuffle(self.output(up_full), FOLD).squeeze(1)


def prepared(x: np.ndarray, metadata: dict) -> np.ndarray:
    """Normalize inputs with the training constants and apply the input ablation."""
    if x.ndim != 4 or tuple(x.shape[2:]) != tuple(metadata["tile_shape"]):
        raise ValueError("Radar array shape does not match the checkpoint grid.")
    if x.shape[1] == 2 and metadata["arm"] == "post":
        x = np.concatenate((np.full_like(x, np.nan), x), axis=1)
    if x.shape[1] != len(BANDS):
        raise ValueError("Expected pre VV/VH followed by post VV/VH.")
    z = course_cnn.standardize(x, metadata)
    if metadata["arm"] == "post":
        z[:, :2] = 0.0
    return z


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[FloodUNet, dict]:
    """Load a local frozen model and its input and threshold metadata."""
    state = torch.load(path, weights_only=True, map_location=device)
    metadata = state["metadata"]
    if metadata["format_version"] != 1 or metadata["bands"] != list(BANDS):
        raise ValueError("Unsupported CNN checkpoint or band order.")
    if metadata["arm"] not in ARMS or metadata["fold"] != FOLD:
        raise ValueError("Unsupported CNN input arm or fold.")
    model = FloodUNet()
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval(), metadata


def predict_array(x: np.ndarray, model: FloodUNet, metadata: dict, batch_size: int = 8) -> np.ndarray:
    """Return flood scores for a (4,H,W) or (N,4,H,W) model-grid array."""
    x = np.asarray(x, dtype=np.float32)
    single = x.ndim == 3
    input_batch = x[None] if single else x
    if not input_batch.size or batch_size <= 0:
        raise ValueError("Radar and batch size must be nonempty and positive.")
    scores = course_cnn.predict_standardized(prepared(input_batch, metadata), model, batch_size)
    return scores[0] if single else scores


def validate(x, y, event, tile_id, split) -> None:
    if x.ndim != 4 or x.shape[1] != len(BANDS) or any(size % (4 * FOLD) for size in x.shape[2:]):
        raise ValueError("Radar requires four bands and grid sides divisible by 16.")
    if y.shape != (len(x), *x.shape[2:]) or not np.isin(y, (-1, 0, 1, 2)).all():
        raise ValueError("Labels must align with radar and use -1, 0, 1, and 2.")
    if any(arr.shape != (len(x),) for arr in (event, tile_id, split)) or len(set(tile_id)) != len(x):
        raise ValueError("The roster must have a unique tile ID, event, and split for each tile.")
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("Expected distinct train, validation, and test splits.")
    groups = [set(event[split == name]) for name in ("train", "validation", "test")]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("An event appears in more than one split.")
    if not np.all(y[split == "test"] == -1):
        raise ValueError("The fitting archive must have test labels withheld.")
    for name in ("train", "validation"):
        subset = y[split == name]
        if not np.any(subset == 2) or not np.any((subset == 0) | (subset == 1)):
            raise ValueError(f"{name} needs both flood and non-flood annotations.")


def select_threshold(probability: np.ndarray, labels: np.ndarray, events: np.ndarray):
    """Keep reference-positive validation events fixed for all thresholds."""
    positive_events = np.unique(events[np.any(labels == 1, axis=(1, 2))])
    eligible = np.isin(events, positive_events)
    if not eligible.any():
        raise ValueError("No reference-positive flood events for validation.")
    return course_cnn.select_threshold(probability[eligible], labels[eligible], events[eligible])


def write_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def fit_arm(x, y, event, tile_id, split, arm, metadata, output) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "freeze.json").exists():
        raise ValueError(f"Output already contains a frozen model: {output}")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    metadata = dict(metadata, arm=arm)
    train = split == "train"
    val = split == "validation"
    test = split == "test"
    x_train, x_val = prepared(x[train], metadata), prepared(x[val], metadata)
    y_train, y_val = y[train], y[val]
    model = FloodUNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LEARNING_RATE)
    history = []
    best = -1.0
    history_path = output / "history.csv"
    checkpoint_path = output / "checkpoint.pt"

    for epoch in range(1, EPOCHS + 1):
        loss = course_cnn.train_epoch(model, opt, x_train, y_train, BATCH_SIZE, rng)
        model.eval()
        probability = course_cnn.predict_standardized(x_val, model, BATCH_SIZE)
        threshold, score, events = select_threshold(probability, y_val, event[val])
        row = dict(epoch=epoch, train_loss=loss, validation_macro_flood_iou=score, threshold=threshold)
        row.update({f"validation_iou_{key}": value for key, value in events.items()})
        history.append(row)
        with history_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if score > best:
            best = score
            chosen = dict(
                metadata, epoch=epoch, threshold=threshold, validation_macro_flood_iou=score,
                validation_flood_iou_by_event=events, parameters=sum(p.numel() for p in model.parameters()),
            )
            pending = checkpoint_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "metadata": chosen}, pending)
            pending.replace(checkpoint_path)
        schedule.step()
        print(json.dumps({"arm": arm, **row}), flush=True)

    model, selected = load_checkpoint(checkpoint_path)
    digest = course_cnn.sha256
    freeze = output / "freeze.json"
    write_json(freeze, dict(
        selected, checkpoint_sha256=digest(checkpoint_path), history_sha256=digest(history_path),
        training_code_sha256=digest(Path(__file__)), reused_code_sha256=digest(Path(course_cnn.__file__)),
        test_labels_read=False, validation_only_selection=True, validation_reference_positive_only=True,
    ))
    scores = predict_array(x[test], model, selected, BATCH_SIZE)
    path = output / "predictions.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, tile_id=tile_id[test], event=event[test], split=split[test],
                 water_probability=scores, mask=(scores >= selected["threshold"]).astype(np.uint8))
    path.with_suffix(".tmp").replace(path)
    write_json(output / "receipt.json", {
        "arm": arm, "freeze_sha256": digest(freeze), "predictions_sha256": digest(path),
        "data_sha256": selected["data_sha256"], "test_labels_read": False, "best_epoch": selected["epoch"],
        "epochs_run": EPOCHS, "validation_tiles": int(val.sum()), "test_tiles": int(test.sum()),
    })


def fit(path: Path, output: Path, threads: int, arms: tuple[str, ...]) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(path, allow_pickle=False) as source:
        x, raw_labels = source["x"], source["y"]
        event, tile_id, split = (source[k].astype(str) for k in ("event", "tile_id", "split"))
    validate(x, raw_labels, event, tile_id, split)
    train = split == "train"
    center, scale = course_cnn.normalization(x[train])
    y = np.where(raw_labels < 0, -1, raw_labels == 2).astype(np.int8)
    metadata = dict(
        format_version=1, bands=list(BANDS), fold=FOLD, seed=SEED, center_db=center, scale_db=scale,
        tile_shape=list(x.shape[2:]), architecture="course U-Net 8/16/32 width with 4x4 lossless patch fold",
        training_epochs=EPOCHS, batch_size=BATCH_SIZE, optimizer="AdamW", weight_decay=0.0001,
        learning_rate=LEARNING_RATE, schedule="cosine annealing", min_learning_rate=MIN_LEARNING_RATE,
        loss="65% masked binary cross entropy and 35% soft Dice", target="label 2 (new flood)",
        selection="highest equal-event validation flood IoU over epochs and thresholds, on the fixed set of reference-positive floods; earliest epoch ties",
        input_ablation="post-only zeros the two standardized pre-event bands; identical architecture",
        threshold_grid=course_cnn.THRESHOLDS.tolist(), torch_version=str(torch.__version__),
        threads=threads, data_sha256=course_cnn.sha256(path),
        event_splits={name: sorted(set(event[split == name].tolist())) for name in ("train", "validation", "test")},
    )
    for arm in arms:
        fit_arm(x, y, event, tile_id, split, arm, metadata, output / arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/tiles.npz")
    cli.add_argument("--output", type=Path, default=ROOT / "cnn")
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--arm", choices=("both", *ARMS), default="both")
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("--threads must be positive")
    fit(args.data, args.output, args.threads, ARMS if args.arm == "both" else (args.arm,))
