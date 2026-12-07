"""Match the ordered IDs in frozen outcome-free forecasts to the independent raw-source cohort."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def verify():
    here = Path(__file__).resolve().parent
    run = here.parent / "models/run_01"
    artifact = run / "fresh_predictions.parquet"
    population = json.loads((here / "cohort.json").read_text())
    receipt = json.loads((run / "fresh_receipt.json").read_text())
    ids = pd.read_parquet(artifact, columns=["id"]).id.to_numpy(dtype="<i8")
    with artifact.open("rb") as stream:
        forecast_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    computed = hashlib.sha256(ids.tobytes()).hexdigest()
    assert receipt["feature_only"] and forecast_digest == receipt["predictions_sha256"]
    assert population["status"] == "PASS" and len(ids) == len(np.unique(ids)) == population["n"]
    assert population["ids_sha256"] == computed
    historical = {}
    archive = here.parents[1] / "section4_rainfall/claims/prepared"
    for split, cutoff in {"train": "2019-01-01", "validation": "2024-01-01"}.items():
        meta = pd.read_parquet(archive / f"metadata_{split}.parquet", columns=["id","dateOfLoss","openDate","asOfDate"])
        usable = meta.openDate.between(meta.dateOfLoss, meta.asOfDate) & meta.openDate.lt(pd.Timestamp(cutoff))
        if split == "train":
            assigned = np.load(run / "training_ids.npy", allow_pickle=False)
        else:
            assigned = pd.read_parquet(run / "validation_predictions.parquet", columns=["id"]).id.to_numpy()
        np.testing.assert_array_equal(assigned, meta.loc[usable, "id"])
        assert not np.intersect1d(ids, assigned).size
        historical[split] = {"rows":len(assigned),"latest_open":str(meta.loc[usable,"openDate"].max().date()),
                             "n_excluded":int((~usable).sum()),"matched_frozen_rows":True}
    result = {"status":"PASS","rows":len(ids),"unique_ids":len(np.unique(ids)),"adjustment_chronology":historical,
              "ordered_source_to_forecast_ids_sha256":computed,"forecast_file_sha256":forecast_digest,
              "fresh_outcomes_read":False}
    (here / "forecast_ids.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    verify()
