"""Capture genuine intake records and follow their payments without refitting."""
from argparse import ArgumentParser
from calendar import monthrange
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SCHEMA = """
CREATE TABLE IF NOT EXISTS study(started TEXT NOT NULL, protocol_sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS intake(
    provider TEXT NOT NULL, claim_key TEXT NOT NULL, property_key TEXT, storm TEXT NOT NULL,
    opened TEXT NOT NULL, loss_year INTEGER NOT NULL, recorded TEXT NOT NULL,
    snapshot TEXT NOT NULL, baseline REAL NOT NULL, six_foot REAL NOT NULL, targeted REAL NOT NULL,
    PRIMARY KEY(provider, claim_key)
);
CREATE TABLE IF NOT EXISTS payment(
    provider TEXT NOT NULL, claim_key TEXT NOT NULL, as_of TEXT NOT NULL, recorded TEXT NOT NULL,
    status TEXT NOT NULL, amount REAL, receipt TEXT NOT NULL,
    PRIMARY KEY(provider, claim_key, as_of),
    FOREIGN KEY(provider, claim_key) REFERENCES intake(provider, claim_key)
);
CREATE TABLE IF NOT EXISTS roster(
    provider TEXT NOT NULL, storm TEXT NOT NULL, expected INTEGER NOT NULL, receipt TEXT NOT NULL,
    recorded TEXT NOT NULL, PRIMARY KEY(provider, storm)
);
"""
FEATURES = (
    "state", "dateOfLoss", "countyCode", "occupancyType", "totalBuildingInsuranceCoverage",
    "originalConstructionDate", "ratedFloodZone", "numberOfFloorsInTheInsuredBuilding",
    "elevatedBuildingIndicator", "basementEnclosureCrawlspaceType", "postFIRMConstructionIndicator",
)
INTAKE_FIELDS = {
    "provider", "claim_key", "property_key", "storm", "opened_at", "property_snapshot_at",
    "property_receipt", "features", "forecast",
}
FORECAST_FIELDS = {"issued_at", "available_at", "upper_ft", "receipt"}


def stamp():
    return datetime.now(timezone.utc)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def instant(value):
    t = datetime.fromisoformat(value)
    if "T" not in value or t.tzinfo is None:
        raise ValueError("An exact timestamp with its UTC offset is required.")
    return t.astimezone(timezone.utc)


def calendar_mature(opened):
    year = opened.year + 2
    return opened.replace(year=year, day=min(opened.day, monthrange(year, opened.month)[1]))


def key(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty source key or receipt.")
    return value


def amount(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Amounts and surge heights must be finite and nonnegative.")
    return float(value)


def batch(path):
    rows = read_json(path)
    return rows if isinstance(rows, list) else [rows]


def fix_assets():
    protocol = HERE / "protocol.json"
    for relative, expected in read_json(protocol)["inputs_sha256"].items():
        if digest(PROJECT / relative) != expected:
            raise ValueError(f"Frozen asset changed: {relative}")
    gate = read_json(PROJECT / "section4_surge_gate/claim_rule/freeze.json")
    code = "section4_surge_gate/claim_rule/model.py"
    if digest(PROJECT / code) != gate["source_sha256"][code]:
        raise ValueError("Frozen claim rule code changed.")
    return digest(protocol)


def open_ledger(path, initializing):
    if initializing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM study").fetchone():
                db.execute("INSERT INTO study VALUES (?,?)", (stamp().isoformat(), fix_assets()))
        return
    if not path.is_file():
        raise ValueError("Initialize the study ledger first.")


def validate_intake(row, started, now):
    if set(row) != INTAKE_FIELDS or set(row["features"]) != set(FEATURES):
        raise ValueError("Provide the exact intake and predictor fields, with no payment fields.")
    for field in ("provider", "claim_key", "storm", "property_receipt"):
        key(row[field], field)
    if row["property_key"] is not None:
        key(row["property_key"], "property_key")
    opened = instant(row["opened_at"])
    if not started <= opened <= now:
        raise ValueError("Claim opening is outside the activated enrollment period.")
    if instant(row["property_snapshot_at"]) > opened:
        raise ValueError("The supplied property snapshot is later than the claim opening.")
    raw = row["features"]
    loss = datetime.fromisoformat(raw["dateOfLoss"]).date()
    if loss.year == 2025 or loss > opened.date():
        raise ValueError("Loss date must precede or match opening and fall outside 2025.")
    if not re.fullmatch("[A-Z]{2}", raw["state"]):
        raise ValueError("Use a two-letter state code.")
    if row["forecast"] is not None:
        forecast = row["forecast"]
        if set(forecast) != FORECAST_FIELDS:
            raise ValueError("Forecast requires issued_at, available_at, upper_ft and receipt.")
        issued, available = instant(forecast["issued_at"]), instant(forecast["available_at"])
        if not opened - timedelta(hours=24) < issued <= available <= opened:
            raise ValueError("Forecast must be current and demonstrably available at intake.")
        key(forecast["receipt"], "forecast.receipt")
        amount(forecast["upper_ft"])
    return opened.isoformat(), loss.year


def capture(db, rows, started):
    now = stamp()
    pending = {}
    for row in rows:
        opened, year = validate_intake(row, started, now)
        k = row["provider"], row["claim_key"]
        contents = canonical(row)
        previous = db.execute("SELECT snapshot FROM intake WHERE provider=? AND claim_key=?", k).fetchone()
        if previous:
            if previous[0] != contents:
                raise ValueError("Intake already exists with different inputs.")
            continue
        if db.execute("SELECT 1 FROM roster WHERE provider=? AND storm=?", (row["provider"], row["storm"])).fetchone():
            raise ValueError("The provider's storm roster has already been sealed.")
        if k in pending and canonical(pending[k][0]) != contents:
            raise ValueError("Batch contains conflicting claim versions.")
        pending[k] = row, opened, year
    if not pending:
        return 0
    sys.path.insert(0, str(PROJECT))
    import pandas as pd
    import torch
    from section4_surge_extension.hybrid.predict import predict
    from section4_surge_gate.claim_rule.model import apply
    from threadpoolctl import threadpool_limits

    scorable = list(pending.values())
    raw = pd.DataFrame([row["features"] for row, _, _ in scorable])
    raw["id"] = range(len(raw))
    raw["surge_ft"] = pd.to_numeric(pd.Series([
        row["forecast"]["upper_ft"] if row["forecast"] is not None else None for row, _, _ in scorable
    ]))
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        predicted, _ = predict(raw)
        raw["baseline"] = predicted["baseline"].to_numpy()
        freeze = read_json(PROJECT / "section4_surge_gate/claim_rule/freeze.json")
        adjustment = apply(raw, freeze).prediction
    for i, (row, opened, year) in enumerate(scorable):
        baseline = float(raw.at[i, "baseline"])
        six_foot = baseline * freeze["factor"] if raw.at[i, "surge_ft"] >= 6 else baseline
        db.execute("INSERT INTO intake VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            row["provider"], row["claim_key"], row["property_key"], row["storm"], opened, year,
            now.isoformat(), canonical(row), baseline, six_foot, float(adjustment.iat[i]),
        ))
    return len(pending)


def append_payments(db, rows):
    now = stamp()
    inserted = 0
    for row in rows:
        if set(row) != {"provider", "claim_key", "as_of", "status", "building_paid", "receipt"}:
            raise ValueError("Provide the exact payment snapshot fields.")
        pair = row["provider"], row["claim_key"]
        claim = db.execute("SELECT opened,recorded FROM intake WHERE provider=? AND claim_key=?", pair).fetchone()
        if not claim:
            raise ValueError("Payment has no registered intake record.")
        as_of = instant(row["as_of"])
        if not instant(claim[1]) <= as_of <= now:
            raise ValueError("Payment valuation is outside the claim's observed history.")
        status = row["status"]
        if status not in {"open", "closed"}:
            raise ValueError("Use a source-supported open or closed status.")
        paid = None if row["building_paid"] is None else amount(row["building_paid"])
        version = (*pair, as_of.isoformat())
        receipt = key(row["receipt"], "receipt")
        existing = db.execute("SELECT status,amount,receipt FROM payment WHERE provider=? AND claim_key=? AND as_of=?", version).fetchone()
        if existing is not None:
            if existing != (status, paid, receipt):
                raise ValueError("Payment version already exists with different values.")
            continue
        db.execute("INSERT INTO payment VALUES (?,?,?,?,?,?,?)", (*version, now.isoformat(), status, paid, receipt))
        inserted += 1
    return inserted


def seal(db, provider, storm, expected, receipt):
    actual = db.execute("SELECT COUNT(*) FROM intake WHERE provider=? AND storm=?", (provider, storm)).fetchone()[0]
    if expected <= 0 or actual != expected:
        raise ValueError(f"Provider roster expected {expected} claims. Ledger contains {actual}.")
    prior = db.execute("SELECT expected,receipt FROM roster WHERE provider=? AND storm=?", (provider, storm)).fetchone()
    if prior is None:
        db.execute("INSERT INTO roster VALUES (?,?,?,?,?)", (provider, storm, expected, key(receipt, "receipt"), stamp().isoformat()))
    elif prior != (expected, receipt):
        raise ValueError("Roster seal already exists with different evidence.")


def status(db):
    return {
        "intake_records": db.execute("SELECT COUNT(*) FROM intake").fetchone()[0],
        "provider_storm_rosters_sealed": db.execute("SELECT COUNT(*) FROM roster").fetchone()[0],
        "payment_versions": db.execute("SELECT COUNT(*) FROM payment").fetchone()[0],
        "stable_property_keys_present": db.execute("SELECT COUNT(property_key) FROM intake").fetchone()[0],
    }


def evaluate(db, valuation, cpi_path):
    import pandas as pd

    if valuation > stamp():
        raise ValueError("Valuation cannot be in the future.")
    data = pd.read_sql_query(
        """SELECT i.provider, i.claim_key, i.property_key, i.storm, i.opened, i.loss_year,
                  i.baseline, i.six_foot, i.targeted, p.status, p.amount, p.as_of
           FROM intake i JOIN roster r ON i.provider=r.provider AND i.storm=r.storm
           LEFT JOIN payment p ON p.provider=i.provider AND p.claim_key=i.claim_key
             AND p.as_of=(SELECT MAX(q.as_of) FROM payment q WHERE q.provider=i.provider
                          AND q.claim_key=i.claim_key AND q.as_of<=?)
           WHERE r.recorded<=?""", db, params=(valuation.isoformat(), valuation.isoformat()),
    )
    if data.empty:
        return {"status": "awaiting sealed storm rosters", **status(db)}
    valid = data.opened.map(lambda value: calendar_mature(instant(value)))
    fully_mature = valid.groupby(data.storm).transform("max").le(valuation)
    data = data.loc[fully_mature].copy()
    if data.empty:
        return {"status": "awaiting 24 months for a complete storm roster", **status(db)}
    data["amount"] = pd.to_numeric(data["amount"], errors="raise")
    ready = data.as_of.notna() & data.status.eq("closed") & data.amount.gt(0)
    mature_version = data.as_of.map(lambda value: instant(value) if value is not None else None)
    ready &= mature_version.ge(data.opened.map(lambda value: calendar_mature(instant(value))))
    count = {
        "claims_in_mature_rosters": len(data), "mature_rosters_by_storm": data.groupby("storm").size().to_dict(), "open_latest": int(data.status.eq("open").sum()),
        "no_payment_snapshot": int(data.as_of.isna().sum()), "missing_amount_latest": int((data.as_of.notna() & data.amount.isna()).sum()),
        "observed_zero_latest": int(data.amount.eq(0).sum()), "eligible_positive_closed": int(ready.sum()),
        "closed_positive_awaiting_mature_snapshot": int((data.status.eq("closed") & data.amount.gt(0) & ~ready).sum()),
    }
    d = data.loc[ready].copy()
    if d.empty:
        return {"status": "awaiting mature positive closed payments", **count}
    cpi = pd.read_csv(cpi_path).set_index("year")["cpi"]
    factor = cpi.loc[2025] / d.loss_year.map(cpi)
    if factor.isna().any() or not factor.map(lambda value: math.isfinite(value) and value > 0).all():
        raise ValueError("Supply published annual CPI-U for every loss year in the evaluation.")
    observed = d.amount * factor
    keyed = d.dropna(subset=["property_key"])
    property_group = [keyed.provider, keyed.property_key]
    arms = {}
    for arm in ("baseline", "six_foot", "targeted"):
        errors = observed.sub(d[arm]).pow(2)
        arms[arm] = {
            "predicted": float(d[arm].sum()),
            "dollar_gap": float(observed.sum() - d[arm].sum()),
            "claim_rmse": math.sqrt(errors.mean()),
            "storm_rmse": math.sqrt(errors.groupby(d.storm).mean().mean()),
            "linked_property_rmse": math.sqrt(errors.loc[keyed.index].groupby(property_group).mean().mean()) if len(keyed) else None,
        }
    baseline, target = arms["baseline"], arms["targeted"]
    passed = abs(target["dollar_gap"]) < abs(baseline["dollar_gap"]) and all(
        target[m] <= baseline[m] for m in ("claim_rmse", "storm_rmse")
    )
    repeated = keyed.groupby(property_group).storm.nunique().gt(1).sum()
    coverage = d.groupby("storm").size().to_dict()
    return {"status": "scored", **count, "valuation": valuation.isoformat(),
            "linked_property_claims": len(keyed), "properties_in_multiple_storms": int(repeated),
            "scored_claims_by_storm": coverage, "observed_total": float(observed.sum()),
            "cpi_sha256": digest(cpi_path), "arms": arms, "targeted_joint_pass": passed}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("command", choices=["init", "status", "capture", "payment", "seal", "evaluate"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--valuation")
    parser.add_argument("--cpi", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    open_ledger(args.ledger, args.command == "init")
    with closing(sqlite3.connect(args.ledger, timeout=60)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        started, expected = db.execute("SELECT started,protocol_sha FROM study").fetchone()
        if args.command in {"init", "status"}:
            result = {"enrollment_started": started, **status(db)}
        elif args.command == "evaluate":
            if args.valuation is None or args.cpi is None:
                parser.error("evaluate requires --valuation and --cpi")
            if fix_assets() != expected:
                raise ValueError("The enrolled study protocol changed.")
            result = evaluate(db, instant(args.valuation), args.cpi)
        else:
            if args.input is None:
                parser.error(f"{args.command} requires --input")
            if fix_assets() != expected:
                raise ValueError("The enrolled study protocol changed.")
            db.execute("BEGIN IMMEDIATE")
            if args.command == "capture":
                result = {"new_intakes": capture(db, batch(args.input), instant(started))}
            elif args.command == "payment":
                result = {"new_payment_versions": append_payments(db, batch(args.input))}
            else:
                for row in batch(args.input):
                    seal(db, **row)
                result = status(db)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, sqlite3.Error) as failure:
        raise SystemExit(str(failure)) from failure
