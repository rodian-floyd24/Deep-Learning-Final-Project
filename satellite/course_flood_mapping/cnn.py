"""Train a small U-Net on the public Sen1Floods11 radar water masks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


THRESHOLDS = np.arange(1, 20, dtype=np.float64) / 20.0
BASE_CHANNELS = 8
SEED = 2026
EPOCHS = 8
PATIENCE = 4
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
BCE_FRACTION = 0.65


class ConvBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
        )


class WaterUNet(nn.Module):
    def __init__(self, channels: int = BASE_CHANNELS) -> None:
        super().__init__()
        self.encode_full = ConvBlock(8, channels)
        self.encode_half = ConvBlock(channels, 2 * channels)
        self.bridge = ConvBlock(2 * channels, 4 * channels)
        self.decode_half = ConvBlock(6 * channels, 2 * channels)
        self.decode_full = ConvBlock(3 * channels, channels)
        self.output = nn.Conv2d(channels, 4, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Fold a 2 x 2 neighborhood into channels to make the spatial encoder cheaper.
        full = self.encode_full(F.pixel_unshuffle(image, 2))
        half = self.encode_half(F.max_pool2d(full, 2))
        bridge = self.bridge(F.max_pool2d(half, 2))
        up_half = F.interpolate(bridge, size=half.shape[-2:], mode="nearest")
        up_half = self.decode_half(torch.cat((up_half, half), dim=1))
        up_full = F.interpolate(up_half, size=full.shape[-2:], mode="nearest")
        up_full = self.decode_full(torch.cat((up_full, full), dim=1))
        return F.pixel_shuffle(self.output(up_full), 2).squeeze(1)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalization(x_train: np.ndarray) -> tuple[list[float], list[float]]:
    clean = np.where(np.isfinite(x_train), x_train, np.nan)
    centers = np.nanmean(clean, axis=(0, 2, 3), dtype=np.float64)
    scales = np.nanstd(clean, axis=(0, 2, 3), dtype=np.float64)
    if not np.isfinite(centers).all() or not (np.isfinite(scales) & (scales > 0)).all():
        raise ValueError("Each radar band needs finite, varying training data.")
    return centers.tolist(), scales.tolist()


def standardize(x_db: np.ndarray, metadata: dict) -> np.ndarray:
    raw = np.asarray(x_db, dtype=np.float32)
    center = np.asarray(metadata["center_db"], dtype=np.float32)[None, :, None, None]
    scale = np.asarray(metadata["scale_db"], dtype=np.float32)[None, :, None, None]
    z = (raw - center) / scale
    z[~np.isfinite(z)] = 0.0  # Fill missing radar with the training-band mean.
    return np.ascontiguousarray(np.clip(z, -6.0, 6.0), dtype=np.float32)


def load_checkpoint(
    checkpoint: str | Path, device: str = "cpu"
) -> tuple[WaterUNet, dict]:
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    metadata = state["metadata"]
    if metadata["format_version"] != 1 or metadata["bands"] != ["VV", "VH"]:
        raise ValueError("Unsupported CNN checkpoint format or band order.")
    model = WaterUNet(metadata["base_channels"])
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval(), metadata


@torch.inference_mode()
def predict_standardized(
    x: np.ndarray, model: WaterUNet, batch_size: int = 8,
) -> np.ndarray:
    device = next(model.parameters()).device
    probabilities = []
    for start in range(0, len(x), batch_size):
        array = torch.from_numpy(x[start : start + batch_size]).to(device)
        array = array.contiguous(memory_format=torch.channels_last)
        probabilities.append(torch.sigmoid(model(array)).cpu().numpy())
    return np.concatenate(probabilities)


def predict_array(
    x_db: np.ndarray, model: WaterUNet, metadata: dict, batch_size: int = 8,
) -> np.ndarray:
    """Score one [2,H,W] tile or a [N,2,H,W] batch, with VV before VH in dB."""
    x_db = np.asarray(x_db)
    single = x_db.ndim == 3
    batch = x_db[None] if single else x_db
    expected = (2, *metadata["tile_shape"])
    if batch.ndim != 4 or not len(batch) or tuple(batch.shape[1:]) != expected:
        raise ValueError(f"Expected radar tiles shaped {expected}, with VV then VH in dB.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    probabilities = predict_standardized(standardize(batch, metadata), model, batch_size)
    return probabilities[0] if single else probabilities


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = target >= 0
    logits = logits[valid]
    truth = target[valid].float()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, truth)
    p = logits.sigmoid()
    dice = (2.0 * (p * truth).sum() + 1.0) / (p.sum() + truth.sum() + 1.0)
    return BCE_FRACTION * cross_entropy + (1.0 - BCE_FRACTION) * (1.0 - dice)


def select_threshold(probability: np.ndarray, y: np.ndarray, events: np.ndarray) -> tuple[float, float, dict]:
    th = THRESHOLDS.astype(probability.dtype)
    event_names = sorted(np.unique(events))
    scores = []
    for event in event_names:
        part = events == event
        truth = y[part]
        valid = truth >= 0
        positive = truth[valid] == 1
        values = probability[part][valid]
        # Bucket each pixel once. Bucket k means it meets the first k cutoffs.
        rank = np.searchsorted(th, values, side="right")
        bins = len(th) + 1
        all_by_bucket = np.bincount(rank, minlength=bins)
        water_by_bucket = np.bincount(rank[positive], minlength=bins)
        predicted_water = np.cumsum(all_by_bucket[::-1])[::-1][1:]
        tp = np.cumsum(water_by_bucket[::-1])[::-1][1:]
        union = positive.sum() + predicted_water - tp
        scores.append(np.divide(tp, union, out=np.ones(len(th)), where=union != 0))
    by_event = np.stack(scores)
    macro = by_event.mean(axis=0)
    choice = max(
        range(len(th)), key=lambda i: (macro[i], -round(abs(THRESHOLDS[i] - 0.50), 8), -i)
    )
    return float(THRESHOLDS[choice]), float(macro[choice]), {
        str(event): float(iou) for event, iou in zip(event_names, by_event[:, choice])
    }


def train_epoch(
    model: WaterUNet,
    optimizer: torch.optim.Optimizer,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    model.train()
    order = rng.permutation(len(y))
    total = []
    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        image, target = x[ids], y[ids]
        # Flips preserve channel order, mask alignment and the modeled pixel size.
        for axis in (-1, -2):
            if rng.random() < 0.5:
                image = np.flip(image, axis=axis)
                target = np.flip(target, axis=axis)
        if not np.any(target >= 0):
            continue
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).contiguous(memory_format=torch.channels_last)
        target_tensor = torch.from_numpy(np.ascontiguousarray(target))
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(image_tensor), target_tensor)
        loss.backward()
        optimizer.step()
        total.append(float(loss.detach()))
    if not total:
        raise ValueError("The training set has no valid label pixels.")
    return float(np.mean(total))


def validate_data(x, y, event, tile_id, split) -> None:
    if x.ndim != 4 or x.shape[1] != 2 or tuple(x.shape[2:]) != (128, 128):
        raise ValueError("Expected paired VV/VH radar tiles at 128 x 128.")
    if y.shape != (len(x), *x.shape[2:]):
        raise ValueError("Radar and label dimensions differ.")
    if any(a.shape != (len(x),) for a in (event, tile_id, split)):
        raise ValueError("Every tile needs an event, unique ID, and split.")
    if len(np.unique(tile_id)) != len(tile_id) or not np.isin(y, (-1, 0, 1)).all():
        raise ValueError("Duplicate tile IDs or unsupported labels.")
    splits = ("train", "validation", "test")
    if set(split) != set(splits):
        raise ValueError("Train, validation and test tile sets must be nonempty.")
    events = [set(event[split == name]) for name in splits]
    if sum(len(group) for group in events) != len(set.union(*events)):
        raise ValueError("An event appears in multiple splits.")
    if not np.all(y[split == "test"] == -1):
        raise ValueError("Test labels must be withheld from the training archive.")
    for name in ("train", "validation"):
        for e in set(event[split == name]):
            labels = y[event == e]
            if not np.any(labels == 1) or not np.any(labels == 0):
                raise ValueError(f"{name} event {e} needs both water and dry labels.")


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit(data: Path, output: Path, batch_size: int, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    with np.load(data, allow_pickle=False) as source:
        x, y = source["x"], source["y"]
        event, tile_id, split = (source[k].astype(str) for k in ("event", "tile_id", "split"))
    validate_data(x, y, event, tile_id, split)
    train = split == "train"
    validation = split == "validation"
    centers, scales = normalization(x[train])
    data_digest = sha256(data)
    metadata = dict(
        format_version=1, name="small U-Net radar water segmenter",
        bands=["VV", "VH"], radar_units="dB",
        tile_shape=list(x.shape[2:]), center_db=centers, scale_db=scales,
        standardized_clip=[-6, 6], base_channels=BASE_CHANNELS, seed=SEED,
        spatial_patch_fold=2,
        thresholds=THRESHOLDS.tolist(), patience=PATIENCE, epochs_max=EPOCHS,
        optimizer="AdamW", learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        loss=f"{BCE_FRACTION:.0%} masked BCE and {1-BCE_FRACTION:.0%} soft Dice loss",
        early_stopping="validation event-macro water IoU, with selected threshold per epoch; exact epoch ties keep earliest",
        training_augmentation="left/right and up/down flips", batch_size=batch_size,
        torch_version=str(torch.__version__), threads=threads, data_sha256=data_digest,
        train_events=sorted(set(event[train].tolist())),
        validation_events=sorted(set(event[validation].tolist())),
        withheld_events=sorted(set(event[split == "test"].tolist())),
    )
    x_train, x_val = standardize(x[train], metadata), standardize(x[validation], metadata)
    y_train, y_val = y[train], y[validation]
    model = WaterUNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.csv"
    if (output / "freeze.json").exists():
        raise ValueError("A frozen CNN already exists here. Choose a fresh output directory.")
    best = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, optimizer, x_train, y_train, batch_size, rng)
        model.eval()
        val_prob = predict_standardized(x_val, model, batch_size)
        chosen, score, per_event = select_threshold(val_prob, y_val, event[validation])
        row = dict(epoch=epoch, train_loss=loss, validation_event_macro_water_iou=score, threshold=chosen)
        row.update({f"validation_iou_{e}": s for e, s in per_event.items()})
        history.append(row)
        with history_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(row, allow_nan=False), flush=True)
        if score > best:
            best, best_epoch = score, epoch
            meta = dict(
                metadata, epoch=epoch, threshold=chosen, validation_event_macro_water_iou=score,
                validation_event_water_iou=per_event,
                parameters=sum(p.numel() for p in model.parameters()),
            )
            pending = output / "checkpoint.tmp"
            torch.save({"model": model.state_dict(), "metadata": meta}, pending)
            pending.replace(output / "checkpoint.pt")
        if epoch - best_epoch >= PATIENCE:
            break
    checkpoint_path = output / "checkpoint.pt"
    model, final_metadata = load_checkpoint(checkpoint_path)
    # The choice is written before inference on any held-out event.
    save_json(
        output / "freeze.json",
        dict(final_metadata, training_script_sha256=sha256(Path(__file__)),
             validation_only_selection=True, test_labels_read=False,
             checkpoint_sha256=sha256(checkpoint_path), history_sha256=sha256(history_path)),
    )
    held = np.flatnonzero(~train)
    probability = predict_array(x[held], model, final_metadata, batch_size)
    mask = (probability >= final_metadata["threshold"]).astype(np.uint8)
    predictions_path = output / "predictions.npz"
    np.savez_compressed(
        predictions_path, indices=held, tile_id=tile_id[held], event=event[held],
        split=split[held], water_probability=probability, mask=mask,
    )
    save_json(output / "receipt.json", {
        "data_sha256": data_digest, "freeze_sha256": sha256(output / "freeze.json"),
        "predictions_sha256": sha256(predictions_path),
        "validation_tiles": int(validation.sum()), "test_tiles": int((split == "test").sum()),
        "test_labels_read": False, "best_epoch": best_epoch, "epochs_run": len(history),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data/tiles.npz")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "cnn")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")
    fit(args.data, args.output, args.batch_size, args.threads)
