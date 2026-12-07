"""Fit the paired three-class U-Net and freeze a validation-only flood cutoff."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import cnn
from recall.run import cutoff_for_target, now, summarize, validate_freeze

CLASSES = ("dry_land", "permanent_water", "new_flood")
ORIGINAL = ROOT / "data/tiles.npz"
PROTOCOL = HERE / "protocol.json"


class ThreeClassUNet(cnn.FloodUNet):
    """Retain the binary U-Net trunk and give each class its own output."""

    def __init__(self):
        super().__init__()
        self.output = nn.Conv2d(self.output.in_channels, len(CLASSES) * cnn.FOLD**2, kernel_size=1)


def train_epoch(model, optimizer, x, y, rng):
    model.train()
    order = rng.permutation(len(y))
    losses = []
    fraction = cnn.course_cnn.BCE_FRACTION
    for start in range(0, len(order), cnn.BATCH_SIZE):
        ids = order[start:start + cnn.BATCH_SIZE]
        radar, label = x[ids], y[ids]
        for axis in (-1, -2):
            if rng.random() < 0.5:
                radar, label = np.flip(radar, axis=axis), np.flip(label, axis=axis)
        if not np.any(label >= 0):
            continue
        image = torch.from_numpy(np.ascontiguousarray(radar)).contiguous(memory_format=torch.channels_last)
        target = torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64))
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        cross_entropy = F.cross_entropy(logits, target, ignore_index=-1)
        valid = target >= 0
        flood = target[valid] == 2
        score = logits.softmax(dim=1)[:, 2][valid]
        dice = (2 * (score * flood).sum() + 1) / (score.sum() + flood.sum() + 1)
        loss = fraction * cross_entropy + (1 - fraction) * (1 - dice)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not losses or not np.isfinite(losses).all():
        raise ValueError("Training requires finite loss on labeled cells.")
    return float(np.mean(losses))


@torch.inference_mode()
def new_flood_scores(model, x, batch_size=8):
    model.eval()
    scores = []
    for start in range(0, len(x), batch_size):
        radar = torch.from_numpy(x[start:start + batch_size]).contiguous(memory_format=torch.channels_last)
        scores.append(model(radar).softmax(dim=1)[:, 2].numpy())
    return np.concatenate(scores)


def fit(output, threads):
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "freeze.json"
    if receipt.exists():
        raise ValueError(f"Already fitted: {receipt}")
    original_recall = validate_freeze()
    digest = cnn.course_cnn.sha256
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cnn.SEED)
    rng = np.random.default_rng(cnn.SEED)
    with np.load(ORIGINAL, allow_pickle=False) as source:
        x, y = source["x"], source["y"]
        event, tile_id, split = (source[k].astype(str) for k in ("event", "tile_id", "split"))
    cnn.validate(x, y, event, tile_id, split)
    train, validation = split == "train", split == "validation"
    if any(not np.any(y[train] == index) for index in range(len(CLASSES))):
        raise ValueError("The original training split must contain all three classes.")
    metadata = {
        "format_version": 1, "architecture": "three-class paired course U-Net",
        "arm": "paired", "bands": list(cnn.BANDS), "fold": cnn.FOLD, "tile_shape": list(x.shape[2:]),
        "classes": list(CLASSES), "seed": cnn.SEED,
        "epochs": cnn.EPOCHS, "batch_size": cnn.BATCH_SIZE, "learning_rate": cnn.LEARNING_RATE,
        "min_learning_rate": cnn.MIN_LEARNING_RATE, "weight_decay": 0.0001,
        "torch_version": str(torch.__version__),
    }
    metadata["center_db"], metadata["scale_db"] = cnn.course_cnn.normalization(x[train])
    train_x, val_x = cnn.prepared(x[train], metadata), cnn.prepared(x[validation], metadata)
    train_y, val_y, val_event = y[train], y[validation], event[validation]
    binary_y = np.where(val_y < 0, -1, val_y == 2).astype(np.int8)
    model = ThreeClassUNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cnn.LEARNING_RATE, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cnn.EPOCHS, eta_min=cnn.MIN_LEARNING_RATE)
    best = -1.0
    frozen = output / "checkpoint.pt"
    rows = []
    for epoch in range(1, cnn.EPOCHS + 1):
        loss = train_epoch(model, optimizer, train_x, train_y, rng)
        scores = new_flood_scores(model, val_x, cnn.BATCH_SIZE)
        _, overlap, _ = cnn.select_threshold(scores, binary_y, val_event)
        rows.append({"epoch": epoch, "training_loss": loss, "validation_max_mean_iou": overlap})
        if overlap > best:
            best = overlap
            chosen = dict(metadata, epoch=epoch, validation_max_mean_iou=overlap)
            staging = frozen.with_suffix(".partial")
            torch.save({"model": model.state_dict(), "metadata": chosen}, staging)
            staging.replace(frozen)
        schedule.step()
        print(f"Epoch {epoch:2d} | train loss {loss:.5f} | validation max mean IoU {overlap:.3%}", flush=True)
    history = output / "history.csv"
    with history.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    state = torch.load(frozen, weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    chosen = state["metadata"]
    scores = new_flood_scores(model, val_x)
    target = original_recall["target_recall"]
    cutoff = cutoff_for_target(val_y, val_event, scores, target)
    validation_metrics = summarize(val_y, val_event, scores, cutoff)
    higher = np.nextafter(np.float32(cutoff), np.float32(np.inf))
    if (validation_metrics["equal_event_recall"] < target - 1e-12
            or summarize(val_y, val_event, scores, higher)["equal_event_recall"] >= target - 1e-12):
        raise ValueError("Recall cutoff failed the exact float32 boundary check.")
    chosen["recall_cutoff"] = cutoff
    staging = frozen.with_suffix(".partial")
    torch.save({"model": model.state_dict(), "metadata": chosen}, staging)
    staging.replace(frozen)
    cnn.write_json(receipt, {
        "frozen_utc": now(), "checkpoint_sha256": digest(frozen), "history_sha256": digest(history),
        "training_source_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL),
        "data_sha256": digest(ORIGINAL), "scoring_implementation_sha256": digest(ROOT / "recall/run.py"),
        "original_cnn_source_sha256": digest(Path(cnn.__file__)),
        "training_tiles": int(train.sum()), "validation_tiles": int(validation.sum()),
        "training_floods": sorted(set(event[train])), "validation_floods": sorted(set(val_event)),
        "training_class_counts": {label: int(np.sum(train_y == i)) for i, label in enumerate(CLASSES)},
        "metadata": chosen, "parameters": sum(p.numel() for p in model.parameters()),
        "validation_recall_target": target, "validation_metrics": validation_metrics,
        "test_labels_read": False,
    })
    print(f"Frozen epoch {chosen['epoch']} at cutoff {cutoff:.8g}; validation recall {validation_metrics['equal_event_recall']:.3%}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "model")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    fit(args.output, args.threads)
