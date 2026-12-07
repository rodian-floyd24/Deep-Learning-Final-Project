"""Rebuild the 2025 outcome-free risk set and verify its source and historical chronology."""
from collections import Counter
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
CLAIMS = STUDY / "claims"
RAIN = PROJECT / "section4_rainfall"
PROC = PROJECT / "section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed"
ASOF = date(2026, 11, 16)
POSITIVE = "state eq 'FL' and yearOfLoss eq 2025 and amountPaidOnBuildingClaim gt 0"


def load(p):
    return json.loads(p.read_text())


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def day(s):
    return date.fromisoformat(s[:10]) if s else None


def main():
    m = load(CLAIMS / "source/manifest.json")
    previous = load(RAIN / "claims/source/manifest.json")
    assert m["signature"] == previous["signature"] and m["signature"]["version"] == 3
    assert m["source"] == "https://www.fema.gov/api/open/v3/NfipClaims"
    assert day(m["as_of"]) == ASOF and m["as_of"] == previous["as_of"] and m["filter"] == POSITIVE
    inventory = load(CLAIMS / "source/calendar_inventory.json")
    assert inventory["2025"]["records_all_statuses"]["count"] == m["all_n"]
    schema = set(m["features"])
    assert "amountPaidOnBuildingClaim" not in schema
    rows = []
    for page in m["feature_pages"]:
        path = (CLAIMS / page["file"]).resolve()
        assert path.parent == CLAIMS / "source/pages" and path.name.startswith("features_")
        assert file_sha(path) == page["sha256"]
        data = json.loads(gzip.decompress(path.read_bytes()))
        part = data["NfipClaims"]
        query = parse_qs(urlsplit(data["metadata"]["url"]).query)
        assert query["$filter"] == [POSITIVE]
        assert set(query["$select"][0].split(",")) == schema
        assert len(part) == page["count"]
        assert all(set(r) == schema and r["state"] == "FL" and r["yearOfLoss"] == 2025 for r in part)
        assert all(day(r["asOfDate"]) == ASOF and day(r["dateOfLoss"]).year == 2025 for r in part)
        rows.extend(part)
    ids = [r["id"] for r in rows]
    assert ids == sorted(set(ids)) and len(rows) == m["positive_n"]
    eligible = [r for r in rows if r["openDate"] and day(r["dateOfLoss"]) <= day(r["openDate"]) <= ASOF]
    ordered = sorted(eligible, key=lambda r: (r["dateOfLoss"], r["id"]))
    expected = np.array([r["id"] for r in ordered], dtype="<i8")
    meta_file = CLAIMS / "prepared/metadata_fresh.parquet"
    meta = pd.read_parquet(meta_file, columns=["id", "dateOfLoss", "asOfDate", "openDate", "intake_valid",
                                               "coverage_nominal", "policyCount", "condominiumCoverageTypeCode"])
    raw = {r["id"]: r for r in rows}
    ids_file = CLAIMS / "prepared/id_fresh.npy"
    mp = np.load(ids_file, allow_pickle=False)
    np.testing.assert_array_equal(mp, meta.id)
    np.testing.assert_array_equal(meta.loc[meta.intake_valid, "id"].to_numpy(), expected)
    for row in meta.itertuples(index=False):
        original = raw[row.id]
        assert row.dateOfLoss.date() == day(original["dateOfLoss"]) and row.asOfDate.date() == ASOF
        source_open = day(original["openDate"])
        assert (None if pd.isna(row.openDate) else row.openDate.date()) == source_open
        assert row.intake_valid == (source_open is not None and row.dateOfLoss.date() <= source_open <= ASOF)
        assert np.isclose(row.coverage_nominal, original["totalBuildingInsuranceCoverage"], equal_nan=True)
        assert (pd.isna(row.policyCount) and original["policyCount"] is None) or row.policyCount == original["policyCount"]
        assert (pd.isna(row.condominiumCoverageTypeCode) and original["condominiumCoverageTypeCode"] is None) or row.condominiumCoverageTypeCode == original["condominiumCoverageTypeCode"]

    old = pd.read_parquet(PROC / "cohort.parquet", columns=["id", "dateOfLoss", "split"])
    history = {}
    for s, years in {"train": (2000, 2018), "validation": (2019, 2020), "test": (2021, 2023)}.items():
        released_ids = np.load(PROC / f"id_{s}.npy", allow_pickle=False)
        part = old[old.split == s]
        assert set(released_ids) == set(part.id)
        ly = pd.to_datetime(part.dateOfLoss).dt.year
        assert ly.between(*years).all() and not np.intersect1d(expected, released_ids).size
        history[s] = {"rows":len(part), "overlapping_fresh_ids":0, "loss_years":[int(ly.min()),int(ly.max())]}
        if s != "test":
            hist = pd.read_parquet(RAIN / f"claims/prepared/metadata_{s}.parquet",
                                   columns=["id","openDate","intake_valid"])
            common = np.load(RAIN / f"models/run_01/common_{s}_ids.npy", allow_pickle=False)
            chosen = hist.set_index("id").loc[common]
            cut = pd.Timestamp("2019-01-01" if s == "train" else "2024-01-01")
            assert (chosen.intake_valid & chosen.openDate.lt(cut)).all()
            history[s].update(frozen_baseline_rows=len(chosen), latest_frozen_open=str(chosen.openDate.max().date()))
    last = pd.read_parquet(RAIN / "claims/prepared/metadata_fresh.parquet", columns=["id","dateOfLoss","openDate"])
    assert last.dateOfLoss.dt.year.eq(2024).all() and not np.intersect1d(expected, last.id).size
    history["rainfall_2024"] = {"rows":len(last), "overlapping_fresh_ids":0, "loss_years":[2024,2024],
                                 "latest_open":str(last.openDate.max().date())}
    loss_dates = [day(r["dateOfLoss"]) for r in ordered]
    loss_counts = Counter(loss_dates)
    most_n = max(loss_counts.values())
    most_date = min(d for d in loss_counts if loss_counts[d] == most_n)
    lag = [(ASOF - d).days for d in loss_dates]
    output = {
        "status":"PASS", "certified_ids_match":True, "n":len(expected), "snapshot":ASOF.isoformat(),
        "ids_sha256":hashlib.sha256(expected.tobytes()).hexdigest(),
        "id_array_file_sha256":file_sha(ids_file), "source_manifest_sha256":file_sha(CLAIMS / "source/manifest.json"),
        "metadata_sha256":file_sha(meta_file), "protocol_sha256":file_sha(STUDY / "protocol.json"),
        "canonical_ids":"Sorted by loss date, then id; signed 8-byte little-endian integers, no header.",
        "counts":{"source_all":m["all_n"],"source_positive":len(rows),"valid_intake":len(expected),
                  "invalid_intake":len(rows)-len(eligible),"unique_loss_dates":len(loss_counts),
                  "most_frequent_loss_date":str(most_date),"most_frequent_loss_date_n":most_n,
                  "by_loss_month":dict(sorted(Counter(str(d)[:7] for d in loss_dates).items())),
                  "loss_to_asof_elapsed_days":[min(lag),max(lag)],
                  "loss_date_range":[str(min(loss_dates)),str(max(loss_dates))],
                  "open_date_range":[str(min(day(r["openDate"]) for r in ordered)),str(max(day(r["openDate"]) for r in ordered))],
                  "claims_opened_after_2025":sum(day(r["openDate"]).year>2025 for r in ordered),
                  "populated_event_designation":sum(r["eventDesignationNumber"] not in (None,"","0",0) for r in ordered),
                  "populated_fico":sum(r["ficoNumber"] not in (None,"","0",0) for r in ordered)},
        "historical_release_checks":history,
        "design_scope":"Independent source-to-eligibility ID sequence. Scoring must verify this sequence/hash against the actual two frozen prediction vectors.",
        "withheld_2025_outcomes_accessed":False,
    }
    (HERE / "cohort.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key:output[key] for key in ["status","n","snapshot","ids_sha256"]}))


if __name__ == "__main__":
    main()
