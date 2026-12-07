"""Fit prespecified class weights and select them using the original validation floods."""
from argparse import ArgumentParser
import csv
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from multiclass.compare import freeze as verify_comparators
from multiclass.train import CLASSES, ORIGINAL, ThreeClassUNet, cnn, new_flood_scores
from recall.run import cutoff_for_target, digest, now, summarize

PROTOCOL = HERE / "protocol.json"
UNWEIGHTED = HERE.parent / "model/freeze.json"
COMPARATOR_VALIDATION = ROOT / "recall/validation_freeze.json"


def fit_epoch(model, optimizer, radar, labels, weights, rng):
    model.train()
    order = rng.permutation(len(labels))
    losses = []
    fraction = cnn.course_cnn.BCE_FRACTION
    for start in range(0, len(order), cnn.BATCH_SIZE):
        indices = order[start:start + cnn.BATCH_SIZE]
        x, y = radar[indices], labels[indices]
        for axis in (-1, -2):
            if rng.random() < 0.5:
                x, y = np.flip(x, axis=axis), np.flip(y, axis=axis)
        if not np.any(y >= 0):
            continue
        image = torch.from_numpy(np.ascontiguousarray(x)).contiguous(memory_format=torch.channels_last)
        target = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        weighted_ce = F.cross_entropy(logits, target, weight=weights, ignore_index=-1)
        valid = target >= 0
        flood = target[valid] == 2
        score = logits.softmax(dim=1)[:, 2][valid]
        dice = (2 * (score * flood).sum() + 1) / (score.sum() + flood.sum() + 1)
        loss = fraction * weighted_ce + (1 - fraction) * (1 - dice)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not losses or not np.isfinite(losses).all():
        raise ValueError("Training must give finite loss on labeled cells.")
    return float(np.mean(losses))


def fit_candidate(x_train, y_train, x_val, y_val, val_event, weights, target, history):
    torch.manual_seed(cnn.SEED)
    rng = np.random.default_rng(cnn.SEED)
    model = ThreeClassUNet().to(memory_format=torch.channels_last)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cnn.LEARNING_RATE, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cnn.EPOCHS, eta_min=cnn.MIN_LEARNING_RATE)
    y_binary = np.where(y_val < 0, -1, y_val == 2).astype(np.int8)
    model_name = f"land{weights[0]}_water{weights[1]}_flood{weights[2]}"
    best = (-1, None, None)
    for epoch in range(1, cnn.EPOCHS + 1):
        loss = fit_epoch(model, optimizer, x_train, y_train, weight_tensor, rng)
        scores = new_flood_scores(model, x_val, cnn.BATCH_SIZE)
        _, overlap, _ = cnn.select_threshold(scores, y_binary, val_event)
        history.writerow({"candidate": model_name, "epoch": epoch, "train_loss": loss, "validation_grid_iou": overlap})
        if overlap > best[0]:
            best = (overlap, epoch, copy.deepcopy(model.state_dict()))
        schedule.step()
        print(f"{model_name} epoch {epoch:2d}  loss {loss:.5f}  val grid IoU {overlap:.3%}", flush=True)
    overlap, epoch, state = best
    model.load_state_dict(state)
    scores = new_flood_scores(model, x_val)
    cutoff = cutoff_for_target(y_val, val_event, scores, target)
    summary = summarize(y_val, val_event, scores, cutoff)
    higher = np.nextafter(np.float32(cutoff), np.float32(np.inf))
    higher_recall = summarize(y_val, val_event, scores, higher)["equal_event_recall"]
    if summary["equal_event_recall"] < target - 1e-12 or higher_recall >= target - 1e-12:
        raise ValueError("Validation cutoff misses the exact recall-target boundary.")
    return {
        "name": model_name, "weights": weights, "epoch": epoch, "validation_grid_iou": overlap,
        "cutoff": cutoff, "validation": summary,
    }, state


def selection_key(candidate, reference):
    valid = candidate["validation"]
    pooled = valid["pooled"]
    eligible = pooled["fn"] <= reference["fn"] and pooled["fp_permanent"] <= reference["fp_permanent"]
    return eligible, valid["equal_event_iou"], -pooled["fp_permanent"], -pooled["fn"]


def fit(output, threads):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "freeze.json").exists():
        raise ValueError(f"Already fitted: {output}")
    prior, _ = verify_comparators()
    target = prior["validation_recall_target"]
    metadata = dict(prior["metadata"])
    if metadata["classes"] != list(CLASSES):
        raise ValueError("The original model does not use the expected class order.")
    reference = prior["validation_metrics"]["pooled"]
    protocol_sha = digest(PROTOCOL)
    candidates = json.loads(PROTOCOL.read_text())["weight_search"]["weights"]
    with np.load(ORIGINAL, allow_pickle=False) as source:
        x, y = source["x"], source["y"]
        event, tile_id, split = (source[k].astype(str) for k in ("event", "tile_id", "split"))
    cnn.validate(x, y, event, tile_id, split)
    train, val = split == "train", split == "validation"
    x_train, x_val = cnn.prepared(x[train], metadata), cnn.prepared(x[val], metadata)
    y_train, y_val, val_event = y[train], y[val], event[val]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    winner = winner_state = top_rank = None
    rows = []
    history_path = output / "history.csv"
    with history_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("candidate", "epoch", "train_loss", "validation_grid_iou"))
        writer.writeheader()
        for weights in candidates:
            candidate, state = fit_candidate(x_train, y_train, x_val, y_val, val_event, weights, target, writer)
            file.flush()
            rank = selection_key(candidate, reference)
            candidate["met_both_validation_guards"] = rank[0]
            if winner is None or rank > top_rank:
                winner, winner_state, top_rank = candidate, state, rank
            valid = candidate["validation"]
            rows.append({
                "candidate": candidate["name"], "land_weight": weights[0], "permanent_water_weight": weights[1],
                "flood_weight": weights[2], "epoch": candidate["epoch"], "cutoff": candidate["cutoff"],
                "mean_recall": valid["equal_event_recall"], "mean_iou": valid["equal_event_iou"],
                "missed_flood_cells": valid["pooled"]["fn"], "land_false_alarm_rate": valid["pooled"]["land_fpr"],
                "permanent_water_false_alarms": valid["pooled"]["fp_permanent"],
                "permanent_water_false_alarm_rate": valid["pooled"]["permanent_water_fpr"],
                "met_both_validation_guards": rank[0],
            })
            print(f"Calibrated {candidate['name']}: IoU {valid['equal_event_iou']:.3%}, "
                  f"misses {valid['pooled']['fn']:,}, water false alarms {valid['pooled']['fp_permanent']:,}.", flush=True)
    if digest(PROTOCOL) != protocol_sha:
        raise ValueError("The weighting protocol changed during training.")
    table = output / "validation_grid.csv"
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata.update(
        architecture="class-weighted three-class paired course U-Net", weights=winner["weights"],
        epoch=winner["epoch"], validation_max_mean_iou=winner["validation_grid_iou"], recall_cutoff=winner["cutoff"],
    )
    checkpoint = output / "checkpoint.pt"
    pending = checkpoint.with_suffix(".partial")
    torch.save({"model": winner_state, "metadata": metadata}, pending)
    pending.replace(checkpoint)
    cnn.write_json(output / "freeze.json", {
        "frozen_utc": now(), "checkpoint_sha256": digest(checkpoint), "data_sha256": digest(ORIGINAL),
        "protocol_sha256": protocol_sha, "training_source_sha256": digest(Path(__file__)),
        "comparator_validation_freeze_sha256": digest(COMPARATOR_VALIDATION),
        "unweighted_freeze_sha256": digest(UNWEIGHTED), "validation_grid_sha256": digest(table),
        "history_sha256": digest(history_path), "training_tiles": int(train.sum()), "validation_tiles": int(val.sum()),
        "validation_recall_target": target, "validation_metrics": winner["validation"],
        "validation_selection_guards": {"maximum_misses": reference["fn"],
                                        "maximum_permanent_water_false_alarms": reference["fp_permanent"],
                                        "winner_met_both": winner["met_both_validation_guards"]},
        "test_labels_read": False, "metadata": metadata,
    })
    print(f"Selected {winner['name']} at epoch {winner['epoch']} and cutoff {winner['cutoff']:.8g}.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "model")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    fit(args.output, args.threads)
