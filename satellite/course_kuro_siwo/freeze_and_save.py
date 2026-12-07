"""Assemble frozen predictions and package the highest-scoring fitted model."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

import numpy as np
from evaluate import ARMS, ROOT, digest, jread


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def gather():
    tiles = ROOT/"data/tiles.npz"
    input_hash = digest(tiles)
    artifacts = {}

    def register(arm, freeze, pred, files, threshold, val, mask, score):
        entry = {
            "freeze": str(freeze.relative_to(ROOT)), "predictions": str(pred.relative_to(ROOT)),
            "validation_flood_iou": val, "threshold": threshold, "mask_key": mask, "score_key": score,
            "additional_files": list(files),
        }
        entry.update({key:str(file.relative_to(ROOT)) for key,file in files.items()})
        entry["sha256"] = {key:digest(ROOT/entry[key]) for key in ("freeze","predictions",*files)}
        artifacts[arm] = entry

    base = ROOT/"baselines"
    freeze, issue = base/"freeze.json", base/"issue.json"
    pred, artifact = base/"test_predictions.npz", base/"models.joblib"
    f, i = jread(freeze), jread(issue)
    if (
        f["data_sha256"] != input_hash
        or f["models_sha256"] != digest(artifact)
        or i["freeze_sha256"] != digest(freeze)
        or i["predictions_sha256"] != digest(pred)
        or f.get("validation_reference_positive_only") is not True
        or f["test_labels_used"] is not False
        or i["test_labels_opened"] is not False
    ):
        raise ValueError("Conventional models fail the frozen-input check.")
    for arm in ARMS[:4]:
        register(arm, freeze, pred, {"artifact":artifact, "receipt":issue}, f["thresholds"][arm],
                 f["validation"][arm]["chosen_macro_flood_iou"], arm, arm+"_score")

    for mode in ("post", "paired"):
        stage = ROOT/"cnn"/mode
        freeze, receipt = stage/"freeze.json", stage/"receipt.json"
        pred, checkpoint = stage/"predictions.npz", stage/"checkpoint.pt"
        f,r = jread(freeze),jread(receipt)
        if (
            f["data_sha256"] != input_hash
            or r["data_sha256"] != input_hash
            or r["freeze_sha256"] != digest(freeze)
            or r["predictions_sha256"] != digest(pred)
            or f["checkpoint_sha256"] != digest(checkpoint)
            or r["test_labels_read"] is not False
            or f["test_labels_read"] is not False
            or f["validation_only_selection"] is not True
            or f.get("validation_reference_positive_only") is not True
        ):
            raise ValueError(f"CNN {mode} fails the frozen-input check.")
        register("cnn_"+mode, freeze, pred, {"checkpoint":checkpoint, "receipt":receipt},
                 f["threshold"], f["validation_macro_flood_iou"], "mask", "water_probability")
    write_json(ROOT/"issued_models.json", artifacts)


def save_winner():
    results = jread(ROOT/"results/summary.json")
    arm = results["benchmark_winner"]
    winner = jread(ROOT/"issued_models.json")[arm]
    for key in ("freeze", "predictions", *winner["additional_files"]):
        path = ROOT/winner[key]
        if digest(path) != winner["sha256"][key]:
            raise ValueError(f"The scored {arm} artifact changed: {key}.")
    with np.load(ROOT/"data/tiles.npz", allow_pickle=False) as source:
        shape = list(source["x"].shape[1:])
    output = ROOT/"best_model"
    output.mkdir(exist_ok=True)
    fields = ("freeze", "checkpoint" if arm.startswith("cnn") else "artifact")
    files = {key:Path(winner[key]).name for key in fields}
    for key, filename in files.items():
        shutil.copy2(ROOT/winner[key], output/filename)
    manifest = {
        "arm":arm, "selected_from":"Prespecified equal-event held-out flood IoU",
        "validation_choice":results["validation_choice"],
        "flood_iou":results["results"][arm]["mean_event_flood_iou"],
        "permanent_water_fpr":results["results"][arm]["pooled_permanent_water_fpr"],
        "input_shape":shape, "channel_order":["pre_vv","pre_vh","post_vv","post_vh"],
        "input_units":"dB after the common source-grid pooling",
        "threshold":winner["threshold"], **files,
        "artifact_sha256":{name:digest(output/name) for name in files.values()},
    }
    write_json(output/"manifest.json",manifest)
    print(f"Best held-out arm saved as {arm}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gather", "save"))
    args = parser.parse_args()
    gather() if args.phase == "gather" else save_winner()
