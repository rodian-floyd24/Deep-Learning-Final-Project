"""Independently replay published paired 2025 endpoints, gate membership and case exclusions."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PUBLISHED = HERE / "comparison"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(got, expected, context, *, atol=1e-7):
    if not math.isclose(float(got), float(expected), rel_tol=1e-11, abs_tol=atol):
        raise ValueError(f"{context} differs: {got} versus {expected}")


def check_values(values, saved, where):
    for key, value in values.items():
        if key not in saved:
            raise KeyError(f"{where}: missing {key}")
        original = saved[key]
        if value is None:
            valid = original is None or original == ""
        elif isinstance(value, bool):
            valid = str(value) == str(original)
        else:
            close(value, original, f"{where}/{key}", atol=.015 if key.endswith("sse") or key=="sse_change" else 1e-7)
            valid = True
        if not valid:
            raise ValueError(f"{where}/{key}: {value} differs from {original}")


def independent_metrics(rows):
    observed = math.fsum(row["observed"] for row in rows)
    n = len(rows)
    if not n or observed <= 0:
        raise ValueError("Positive paired records required")
    stats = {"n":n,"raised":sum(row["adjusted"] > row["baseline"] for row in rows)}
    for field, prefix in [("baseline","base_"),("adjusted","adj_")]:
        predicted = math.fsum(r[field] for r in rows)
        errors = [r[field] - r["observed"] for r in rows]
        squared = math.fsum(e * e for e in errors)
        part = {"observed":observed, "predicted":predicted, "shortfall":observed - predicted,
                "absolute_gap":abs(observed - predicted), "predicted_share":predicted / observed,
                "sse":squared, "mae":math.fsum(abs(e) for e in errors) / n,
                "rmse":math.sqrt(squared/n)}
        stats.update({prefix + k:v for k,v in part.items()})
    gap_gain = stats["base_absolute_gap"] - stats["adj_absolute_gap"]
    rmse_delta = stats["adj_rmse"] - stats["base_rmse"]
    # Sum actual claim-level changes directly to avoid subtracting large portfolio sums.
    sse_delta = math.fsum((r["adjusted"]-r["observed"])**2 - (r["baseline"]-r["observed"])**2 for r in rows)
    stats.update(gap_reduction=gap_gain, rmse_change=rmse_delta, sse_change=sse_delta,
                 fraction_gap_removed=gap_gain/stats["base_absolute_gap"] if stats["base_absolute_gap"] else None,
                 joint_pass=(gap_gain > 0 and rmse_delta <= 0))
    return stats


def verify_published_rows(rows, filename, expected):
    with (PUBLISHED/filename).open() as file:
        saved = list(csv.DictReader(file))
    lookup = {(r["grouping"],r["group"]):r for r in saved}
    if len(lookup) != len(saved) or set(lookup) != set(expected):
        raise ValueError(f"Unexpected combination of group levels in {filename}")
    passed = Counter()
    for key, selected in expected.items():
        values = independent_metrics([r for r in rows if selected(r)])
        check_values(values, lookup[key], f"{filename}/{key}")
        if values["joint_pass"]:
            passed[key[0]] += 1
    return dict(passed)


def main():
    receipt_path = PUBLISHED/"receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["committed_utc"] > receipt["scored_utc"]:
        raise ValueError("Fresh results predate forecast commitment")
    required = {"results.json","paired_fresh.parquet","groups.csv","sensitivity.csv","portfolio.csv"}
    if set(receipt["outputs"]) != required:
        raise ValueError("Unexpected published outputs")
    for name, expected in receipt["outputs"].items():
        if sha(PUBLISHED/name) != expected:
            raise ValueError("Mismatched output digest for " + name)
    result = json.loads((PUBLISHED/"results.json").read_text())
    ids_path = HERE/"claims/prepared/id_fresh.npy"
    if sha(ids_path) != receipt["binding"][ids_path.name]:
        raise ValueError("Source ID digest mismatch")
    rows = pq.read_table(PUBLISHED/"paired_fresh.parquet").to_pylist()
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or ids != np.load(ids_path,allow_pickle=False).tolist():
        raise ValueError("Published pairs differ from the complete intake-valid 2025 ID sequence")
    cutoff, weight = float(result["threshold"]), float(result["weight"])
    q = float(result["risk_gate_threshold"])
    if not (cutoff>0 and 0 <= q <= 1 and weight in (.25,.50,.75,1.)):
        raise ValueError("Invalid thresholds or weight")
    for row in rows:
        observed, base, adj = row["observed"], row["baseline"], row["adjusted"]
        prob, capped, excess = row["tail_probability"], row["capped_mean"], row["excess_mean"]
        if not all(math.isfinite(x) for x in (observed,base,adj,prob,capped,excess)):
            raise ValueError("Nonfinite paired input")
        if not (0 <= prob <= 1 and 0 < capped <= cutoff+1e-8 and min(excess,observed,base)>0):
            raise ValueError("Invalid component support")
        if not (row["dateOfLoss"].year == 2025 and row["dateOfLoss"] <= row["openDate"] <= row["asOfDate"]):
            raise ValueError("Pair violates loss-year or opening chronology")
        gated = prob >= q
        raised = adj > base
        if row["high_risk"] != gated or row["large_observed"] != (observed>cutoff) or row["raised"] != raised:
            raise ValueError("Independent gate, threshold or raised membership differs")
        tail = capped + prob * excess
        delta = max(0., tail - base) if gated else 0.
        close(tail,row["tail_mean"],"tail mean")
        close(delta,row["increment"],"gate increment")
        close(base + weight*delta,adj,"adjusted prediction")
        close((adj-observed)**2-(base-observed)**2, row["squared_error_change"], "squared-error change", atol=.015)
        row["date"] = row["dateOfLoss"].strftime("%Y-%m-%d")
        row["month"] = row["date"][:7]
    summary = independent_metrics(rows)
    check_values(summary,result["summary"],"full cohort")
    with (PUBLISHED/"portfolio.csv").open() as file:
        portfolio = list(csv.DictReader(file))
    if [r["model"] for r in portfolio] != ["baseline","adjusted"]:
        raise ValueError("Missing or duplicated portfolio model")
    for prefix, saved in zip(["base_","adj_"],portfolio):
        values = {k.removeprefix(prefix):v for k,v in summary.items() if k.startswith(prefix)}
        check_values({"n":len(rows), **values},saved,"portfolio "+saved["model"])
    dates = Counter(r["date"] for r in rows)
    dominant = min(dates,key=lambda d:(-dates[d],d))
    if result["modal_date"] != dominant:
        raise ValueError("Modal date differs")
    high = sum(r["high_risk"] for r in rows)
    large = sum(r["large_observed"] for r in rows)
    extras = {"high_risk":high,"raised":summary["raised"],"realized_above_threshold":large,
              "raised_above_threshold":sum(r["raised"] and r["large_observed"] for r in rows),
              "gated_above_threshold":sum(r["high_risk"] and r["large_observed"] for r in rows),
              "modal_date_claims":dates[dominant],"added_dollars":math.fsum(r["adjusted"]-r["baseline"] for r in rows),
              "largest_adjustment":max(r["adjusted"]-r["baseline"] for r in rows),"loss_months":len({r["month"] for r in rows})}
    check_values(extras,result,"paired counts")
    groups, excluded = {}, {}
    for grouping,field in [("realized_large","large_observed"),("risk_gate","high_risk"),("raised","raised"),("loss_month","month")]:
        for level in {row[field] for row in rows}:
            groups[(grouping,str(level))] = lambda row,f=field,v=level: row[f] == v
            if field == "month" and any(r[field] != level for r in rows):
                excluded[("exclude_loss_month",level)] = lambda row,v=level: row["month"] != v
    if dates[dominant] < len(rows):
        excluded[("exclude_modal_date",dominant)] = lambda row: row["date"] != dominant
    verify_published_rows(rows,"groups.csv",groups)
    passed = verify_published_rows(rows,"sensitivity.csv",excluded)
    audit = dict(status="PASS",verified_utc=datetime.now(timezone.utc).isoformat(),
                 comparison_receipt_sha256=sha(receipt_path), verifier_sha256=sha(Path(__file__)),
                 paired_sha256=receipt["outputs"]["paired_fresh.parquet"],rows=len(rows),
                 source_id_sequence_identical=True,all_scores_independently_recalculated=True,
                 risk_gate_membership_independently_recomputed=True,gate_probability_threshold=q,
                 source_targets_opened_by_verifier=False,realized_threshold_2025usd=cutoff,weight=weight,
                 primary_joint_pass=summary["joint_pass"],subgroups_verified=len(groups),sensitivity_rows_verified=len(excluded),
                 sensitivity_months_verified=sum(k[0]=="exclude_loss_month" for k in excluded),
                 leave_month_out_joint_passes=passed.get("exclude_loss_month",0),
                 leave_modal_day_out_joint_pass=bool(passed.get("exclude_modal_date",0)),modal_day=dominant,
                 method="PyArrow paired row dictionaries, Python math.fsum and direct squared-error differences.")
    out = HERE/"audit/fresh_scores.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    temp.replace(out)
    print(json.dumps(audit))

if __name__=="__main__":
    main()
