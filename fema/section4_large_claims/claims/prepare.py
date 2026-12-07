"""Prepare feature-only 2025 rows, verify their identity, then mechanically seal payments separately."""
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4_rainfall.claims.prepare import array, digest, markers, normalize, save, RELEASE, PROCESSED
from src.preprocess import occupancy_group

OUT = HERE / "prepared"
YEAR = 2025
SOURCE = HERE / "source/manifest.json"
META_COLUMNS = ["id","asOfDate","dateOfLoss","openDate","countyCode","loss_year","coverage_2025",
                "policyCount","condominiumCoverageTypeCode","eventDesignationNumber","ficoNumber",
                "occupancy_group","coverage_nominal","split","intake_valid","prior_event_overlap"]


def pages(entries):
    frames = []
    for entry in entries:
        path = HERE / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Acquisition checksum mismatch in " + str(path))
        with gzip.open(path, "rt") as stream:
            rows = json.load(stream)["NfipClaims"]
        if len(rows) != entry["count"] or rows[0]["id"] != entry["first_id"] or rows[-1]["id"] != entry["last_id"]:
            raise ValueError("Page range differs from frozen acquisition")
        frames.append(pd.DataFrame.from_records(rows))
    return pd.concat(frames, ignore_index=True)


def previous_claims():
    columns = ["id","eventDesignationNumber","ficoNumber"]
    older = pd.read_parquet(PROCESSED / "cohort.parquet", columns=columns)
    last = pd.read_parquet(PROJECT / "section4_rainfall/claims/prepared/metadata_fresh.parquet", columns=columns)
    return pd.concat([older, last], ignore_index=True)


def date_span(days):
    clean = days.dropna()
    return {"count": int(len(clean)), "min_days": int(clean.min()), "median_days": float(clean.median()),
            "max_days": int(clean.max()), "less_than_180_days": int(clean.lt(180).sum()),
            "less_than_365_days": int(clean.lt(365).sum())}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(SOURCE.read_text())
    prior_manifest = PROJECT / "section4_rainfall/claims/source/manifest.json"
    prior_source = json.loads(prior_manifest.read_text())
    if manifest["signature"] != prior_source["signature"] or manifest["as_of"] != prior_source["as_of"]:
        raise ValueError("The 2025 and development studies use different provider vintages")
    release_files = {r.split("  ", 1)[1]: r.split("  ", 1)[0] for r in (RELEASE / "SHA256SUMS").read_text().splitlines()}
    prep_path = RELEASE / "artifacts/neural_preprocessor.joblib"
    for file in (prep_path, RELEASE / "artifacts/preprocessing_manifest.json", PROCESSED / "cohort.parquet"):
        if digest(file) != release_files[str(file.relative_to(RELEASE))]:
            raise ValueError("Prior release differs from its manifest")
    data = pages(manifest["feature_pages"])
    if len(data) != manifest["positive_n"] or not data.id.is_unique or not data.id.is_monotonic_increasing:
        raise ValueError("Feature query incomplete, duplicated or unordered")
    if set(data.state) != {"FL"} or set(data.yearOfLoss) != {YEAR} or set(data.asOfDate) != {manifest["as_of"]}:
        raise ValueError("Fresh source scope mismatch")
    original_ids = data.id.to_numpy(dtype=np.int64).copy()
    prior = previous_claims()
    if np.isin(original_ids, prior.id).any():
        raise ValueError("Fresh claim ID occurs in a prior development or scored period")
    overlaps = {}
    data["prior_event_overlap"] = False
    for key in ("eventDesignationNumber","ficoNumber"):
        historical = set(markers(prior[key]).dropna())
        current = markers(data[key])
        shared = current.isin(historical)
        data["prior_event_overlap"] |= shared
        overlaps[key] = {"populated": int(current.notna().sum()), "overlap_records": int(shared.sum()),
                         "overlap_keys": sorted(set(current[shared].dropna()))}
    precision = {}
    for key in ("asOfDate","dateOfLoss","openDate"):
        precise = pd.to_datetime(data[key], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
        day = precise.dt.normalize()
        precision[key + "_nonmidnight"] = int((precise.notna() & precise.ne(day)).sum())
        data[key] = day
    if data.dateOfLoss.isna().any() or not data.dateOfLoss.dt.year.eq(YEAR).all():
        raise ValueError("Loss year inconsistent with complete-year cohort")
    data["loss_year"] = data.dateOfLoss.dt.year
    data["intake_valid"] = data.openDate.between(data.dateOfLoss, data.asOfDate)
    data["split"] = "fresh"
    age = (data.dateOfLoss - normalize(data.originalConstructionDate)).dt.days / 365.2425
    data["building_age"] = age.where(age.between(0, 200))
    nominal = pd.to_numeric(data.totalBuildingInsuranceCoverage, errors="coerce")
    data["coverage_nominal"] = nominal.where(nominal.ge(0) & np.isfinite(nominal))
    data["coverage_2025"] = data.coverage_nominal
    data["occupancy_group"] = data.occupancyType.map(occupancy_group)
    county = data.countyCode.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    valid_counties = set(pd.read_csv(PROJECT / "data/raw/florida_counties.csv",dtype=str).countyCode)
    data["countyCode"] = county.mask(county.notna() & ~county.isin(valid_counties), "__UNKNOWN_DOCUMENTATION__")
    data = data.sort_values(["dateOfLoss","id"]).reset_index(drop=True)
    ids = data.id.to_numpy(dtype=np.int64)
    processor = joblib.load(prep_path)
    neural = np.asarray(processor.transform(data), dtype=np.float32)
    classical = neural[:,processor.classical_indices].copy()
    if neural.shape != (len(ids),115) or classical.shape != (len(ids),108) or not np.isfinite(neural).all():
        raise ValueError("Fresh frozen reference features have unexpected shape or value")
    array(OUT/"id_fresh.npy",ids)
    array(OUT/"X_fresh.npy",neural)
    array(OUT/"X_classical_fresh.npy",classical)
    table = OUT/"metadata_fresh.parquet"
    data[META_COLUMNS].to_parquet(table.with_suffix(".partial"),index=False)
    table.with_suffix(".partial").replace(table)
    meta = pd.read_parquet(table)
    np.testing.assert_array_equal(meta.id, np.load(OUT/"id_fresh.npy",allow_pickle=False))
    names = json.loads((RELEASE/"artifacts/preprocessing_manifest.json").read_text())
    classical_ix = [names["feature_names"].index(k) for k in names["classical_feature_names"]]
    np.testing.assert_array_equal(np.load(OUT/"X_fresh.npy",allow_pickle=False)[:,classical_ix],
                                  np.load(OUT/"X_classical_fresh.npy",allow_pickle=False))
    m = meta[meta.intake_valid].copy()
    counts = m.dateOfLoss.dt.month.value_counts().reindex(range(1,13),fill_value=0)
    events = markers(m.eventDesignationNumber).fillna("Unassigned").value_counts()
    report = dict(rows=len(meta),file_sha256=digest(table),valid_intake_rows=len(m),missing_open=int(meta.openDate.isna().sum()),
                  prior_to_loss=int((meta.openDate < meta.dateOfLoss).sum()), after_asof=int((meta.openDate > meta.asOfDate).sum()),
                  unknown_county=int((~meta.countyCode.isin(valid_counties)).sum()), prior_ids_checked=int(prior.id.nunique()),
                  positive_prior_event_overlap=int(meta.prior_event_overlap.sum()),earliest_open=str(m.openDate.min().date()),
                  latest_open=str(m.openDate.max().date()), earliest_loss=str(m.dateOfLoss.min().date()),latest_loss=str(m.dateOfLoss.max().date()),
                  intake_after_loss_year_end=int(m.openDate.dt.year.gt(YEAR).sum()),
                  loss_to_snapshot=date_span((m.asOfDate-m.dateOfLoss).dt.days),
                  opening_to_snapshot=date_span((m.asOfDate-m.openDate).dt.days),
                  loss_to_opening=date_span((m.openDate-m.dateOfLoss).dt.days),
                  intake_valid_counties=int(m.loc[m.countyCode.isin(valid_counties),"countyCode"].nunique()),
                  intake_valid_loss_month_counts={str(i):int(n) for i,n in counts.items()},
                  intake_valid_events={str(e):int(n) for e,n in events.items()}, **precision)
    files = ["metadata_fresh.parquet","X_fresh.npy","X_classical_fresh.npy","id_fresh.npy"]
    hashes = {f:digest(OUT/f) for f in files}
    save(OUT/"feature_checks.json",dict(status="PASS",metadata=report,input_sha256=hashes,
          reference_encoder=release_files[str(prep_path.relative_to(RELEASE))],
          disjoint_from_all_2000_2024_positive_ids=True,
          finite_115_and_classical_projection_108=True,loss_year_2025_only=True,alignment="dateOfLoss then ID",
          outcomes_accessed_for_feature_checks=False))
    # Mechanical label preparation is isolated from all feature construction and fitting.
    y = pages(manifest["withheld_target_pages"])
    np.testing.assert_array_equal(y.id.to_numpy(),original_ids)
    amounts = pd.to_numeric(y.set_index("id",verify_integrity=True).loc[ids,"amountPaidOnBuildingClaim"],errors="raise").to_numpy(dtype=np.float64)
    if not (np.isfinite(amounts) & (amounts > 0)).all():
        raise ValueError("2025 positive target filter was violated")
    sealed = HERE/"withheld/y_fresh.npy"
    array(sealed,amounts)
    target = dict(path="withheld/y_fresh.npy",id_path="prepared/id_fresh.npy",sha256=digest(sealed),
                  rows=len(meta),unit="2025 USD, factor 1",target="amountPaidOnBuildingClaim, positive observed building payments")
    save(OUT/"fresh_manifest.json",dict(source_snapshot=manifest["as_of"],loss_year=YEAR,all_loss_records=manifest["all_n"],
         positive_loss_records=manifest["positive_n"],excluded_invalid_loss_date=0,embargoed_prior_event=0,event_coverage=overlaps,
         metadata=report,cpi={"factor":1.0,"basis":"2025 nominal amounts are already in the reporting unit"},
         target=target,input_sha256=hashes,source_manifest_sha256=digest(SOURCE),
         calendar_inventory_sha256=digest(HERE/"source/calendar_inventory.json"),
         original_preprocessor_sha256=digest(prep_path),completed_utc=datetime.now(timezone.utc).isoformat(),
         payment_followup="Published as-of payments with unequal follow-up conditional on a positive payment observed by the snapshot."))
    print("2025 features aligned and payment vector sealed.", json.dumps(report))

if __name__=="__main__":
    prepare()
