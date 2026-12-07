"""Audit OpenFEMA property linkage and record dates using metadata fields only."""
import json
from pathlib import Path

import pandas as pd
from pyarrow.parquet import ParquetFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATASETS = {
    "Florida public extract": "data/raw/claims.parquet",
    "Florida modeling cohort": "data/processed/cohort.parquet",
    "Three earlier external storms": "section4_surge_extension/source/claims.parquet",
    "Seven earlier holdout storms": "section4_surge_gate/source/claims.parquet",
}
DATE_FIELDS = ["dateOfLoss", "openDate", "asOfDate", "mostRecentPaymentDate"]
LOCATION_FIELDS = ["countyCode", "reportedZipCode", "censusGeoid", "latitude", "longitude"]


def dates(series):
    return pd.to_datetime(series, format="mixed", utc=True, errors="coerce")


def public_date_audit(frame):
    clocks = {name: dates(frame[name]) for name in DATE_FIELDS if name in frame}
    opened = clocks["openDate"]
    as_of = clocks["asOfDate"]
    loss = clocks["dateOfLoss"]
    open_day = opened.dt.normalize()
    as_of_day = as_of.dt.normalize()
    comparable = opened.notna() & as_of.notna()
    last_payment = clocks.get("mostRecentPaymentDate")
    non_midnight_open = opened.notna() & opened.ne(open_day)
    mature = open_day.le(as_of_day - pd.DateOffset(years=2))
    assert loss.dt.year.dropna().le(2024).all()
    assert frame.id.notna().all()
    summary = {
        "records": len(frame),
        "record_ids_unique": frame.id.nunique(),
        "open_date_present": int(opened.notna().sum()),
        "open_date_non_midnight": int(non_midnight_open.sum()),
        "opens_before_loss_day": int(open_day.lt(loss.dt.normalize()).sum()),
        "as_of_date_present": int(as_of.notna().sum()),
        "as_of_same_open_day": int((comparable & as_of_day.eq(open_day)).sum()),
        "as_of_later_than_open_day": int((comparable & as_of_day.gt(open_day)).sum()),
        "as_of_earlier_than_open_day": int((comparable & as_of_day.lt(open_day)).sum()),
        "as_of_distinct_days": int(as_of_day.nunique()),
        "at_least_24_calendar_months_since_open": int(mature.sum()),
    }
    if last_payment is not None:
        summary["last_payment_date_present"] = int(last_payment.notna().sum())
        summary["last_payment_after_24_months_since_open"] = int(
            last_payment.dt.normalize().gt(open_day + pd.DateOffset(years=2)).sum()
        )
    return summary


def location_completeness(frame):
    rows = []
    keys = [
        ["latitude", "longitude"],
        ["reportedZipCode", "censusGeoid"],
        LOCATION_FIELDS,
    ]
    for cols in keys:
        known = frame[cols].dropna()
        known = known.loc[~known.astype("string").eq("").any(axis=1)]
        size = known.groupby(cols, observed=True, sort=False).size()
        rows.append({
            "geography_fields": ", ".join(cols),
            "complete_claim_records": len(known),
            "distinct_geography_buckets": len(size),
            "claim_records_in_shared_buckets": int(size[size.gt(1)].sum()),
            "most_claim_records_in_one_bucket": int(size.max()),
        })
    return rows


def archived_storm_forecast_audit():
    path = ROOT / "section4_surge_gate/evaluation/issued.parquet"
    columns = ["id", "yearOfLoss", "cutoff_utc", "issued_utc", "available_utc"]
    issued = pd.read_parquet(path, columns=columns)
    assert issued.id.is_unique and issued.yearOfLoss.le(2024).all()
    cutoff = dates(issued.cutoff_utc)
    public = dates(issued.available_utc)
    issued_at = dates(issued.issued_utc)
    assert cutoff.notna().all()
    assert public[public.notna()].ge(issued_at[public.notna()]).all()
    assert public[public.notna()].le(cutoff[public.notna()]).all()
    return {
        "claims": len(issued),
        "cutoff_always_midnight_utc": bool(cutoff.eq(cutoff.dt.normalize()).all()),
        "matched_forecast_available_before_or_at_cutoff": int(public.notna().sum()),
        "forecast_issued_after_conservative_cutoff": int(issued_at.gt(cutoff).sum()),
    }


def main():
    dictionary = pd.read_csv(ROOT / "provenance/data_dictionary.csv").set_index("name")
    summaries = []
    for label, relative in DATASETS.items():
        source = ROOT / relative
        fields = ParquetFile(source).schema_arrow.names
        selected = [col for col in ["id", *DATE_FIELDS, *LOCATION_FIELDS] if col in fields]
        frame = pd.read_parquet(source, columns=selected)
        counts = public_date_audit(frame)
        summaries.append({"dataset": label, "source_path": relative, "schema_fields": len(fields), **counts})
        if label == "Florida public extract":
            assert set(fields) == set(dictionary.index), "Unreviewed OpenFEMA fields"
            pd.DataFrame(location_completeness(frame)).to_csv(HERE / "location_buckets.csv", index=False)
    pd.DataFrame(summaries).to_csv(HERE / "public_claim_dates.csv", index=False)
    values = {
        "confirmed_stable_property_fields": [],
        "public_input_versions_at_intake_available": False,
        "forecast_clock": archived_storm_forecast_audit(),
        "dictionary_source": "provenance/data_dictionary.csv",
        "dictionary_fields": len(dictionary),
    }
    (HERE / "receipt.json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()
