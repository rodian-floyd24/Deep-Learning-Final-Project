"""Render the intake-rainfall study from the published comparison and provenance."""
from __future__ import annotations

import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = {"gamma": "Gamma GLM", "hybrid": "Gamma–neural hybrid", "adjustment": "Simpler adjustment"}
ARMS = {"none": "None", "24h": "24 h", "72h": "72 h", "24h_72h": "24 + 72 h"}
PERIODS = {"train": "Training, 2000–2018", "validation": "Validation, 2019–2020", "fresh": "Fresh, 2024"}
BOTH = "24h_72h"
EVENTS = {"FL0124": "Hurricane Helene", "FL0224": "Hurricane Milton", "Unassigned": "No designation"}


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def money(value, decimals=0):
    return f"${value:,.{decimals}f}"


def total(value):
    if abs(value) >= 1e9:
        return f"${value/1e9:,.3f} billion"
    return f"${value/1e6:,.2f} million"


def change(value, decimals=0):
    if abs(value) < 0.5 * 10**-decimals:
        return money(0, decimals)
    return ("+" if value > 0 else "−") + money(abs(value), decimals)


def pct(value):
    return f"{100*value:,.2f}%"


def model_list(ids):
    names = [MODELS[x] for x in ids]
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + ", and " + names[-1]


def label_event(value):
    return EVENTS.get(str(value), f"Designation {value}")


def table(headers, rows, caption=""):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = []
    for row in rows:
        first, *rest = row
        cells = "".join(f"<td>{escape(str(x))}</td>" for x in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return (f'<div class="scroll"><table><caption>{escape(caption)}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def link(path, label):
    return f'<a href="{escape(path, quote=True)}">{escape(label)}</a>'


def verify(comparison, receipt, audit, coverage, fresh):
    expected = sorted((m, a) for m in MODELS for a in ARMS)
    assert sorted(zip(fresh.model, fresh.arm)) == expected
    assert audit["status"] == "PASS"
    assert digest(HERE / "audit/asof.json") == receipt["binding"]["pre_outcome_audit"]
    for name, value in audit["coverage_files_sha256"].items():
        assert digest(HERE / "audit" / name) == value
    for name, value in receipt["outputs"].items():
        assert digest(comparison / name) == value, name
    pairs = pd.read_parquet(comparison / "paired_fresh.parquet")
    n = len(pairs)
    assert n == receipt["fresh_n"] == coverage.at["fresh", "matched_records"]
    assert coverage.at["validation", "matched_records"] == receipt["validation_n"]
    assert pairs.id.is_unique and pairs.id.notna().all()
    obs = pairs.observed.to_numpy()
    assert np.isfinite(obs).all() and (obs > 0).all()
    for row in fresh.itertuples(index=False):
        pred = pairs[f"{row.model}_{row.arm}"].to_numpy()
        err = pred - obs
        np.testing.assert_allclose([row.rmse, row.mae, row.predicted_to_observed, row.n],
                                   [np.sqrt(np.mean(err**2)), np.mean(np.abs(err)), pred.sum() / obs.sum(), n],
                                   rtol=1e-10)


def compare_ranked(both):
    order = both.sort_values("rmse", kind="stable")
    winner = order.iloc[0]
    tied = np.isclose(order.rmse.to_numpy(), winner.rmse, rtol=0, atol=0.005)
    winners = [MODELS[m] for m in order.index[tied]]
    lead = (" and ".join(winners) + (" tied at " if len(winners) > 1 else " had the lowest both-window 2024 RMSE at ")
            + money(winner.rmse, 2))
    if all(tied):
        return "All three models had the same 2024 RMSE to the cent, " + money(winner.rmse, 2) + "."
    contrasts = [f"{money(r.rmse-winner.rmse, 2)} below the {MODELS[m]}"
                 for m, r in order.loc[~tied].iterrows()]
    return lead + ", " + " and ".join(contrasts) + "."


def draw_rainfall_gains(fresh):
    """Plot all fresh weather contrasts on one dollar scale, retaining small adverse effects."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(8.3, 3.75), layout="constrained")
    y = np.arange(len(MODELS))[::-1]
    arms = [("24h", "24 h", "#34718d", "o"), ("72h", "72 h", "#b25124", "s"),
            (BOTH, "24 + 72 h", "#0a6658", "D")]
    data = []
    for (arm, label, color, marker), shift in zip(arms, [.21, 0, -.21]):
        gains = np.array([fresh.at[(m, "none"), "rmse"] - fresh.at[(m, arm), "rmse"] for m in MODELS])
        data.extend(gains.tolist())
        ax.hlines(y + shift, 0, gains, color=color, linewidth=1.4, alpha=.7)
        ax.scatter(gains, y + shift, label=label, color=color, marker=marker, s=38, zorder=3)
    width = max(1., max(0, max(data))-min(0, min(data)))
    ax.set_xlim(min(0, min(data)) - .07*width, max(0, max(data)) + .07*width)
    ax.set_ylim(-.5, 2.55)
    ax.axvline(0, color="#213d46", lw=1.1)
    ax.xaxis.grid(True, color="#dee6e5", lw=.75)
    ax.set_axisbelow(True)
    ax.set_yticks(y, list(MODELS.values()))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("2024 RMSE gain from rainfall (2025 dollars per claim)")
    ax.text(0, 1.08, "Change relative to each model’s no-rain forecast", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="bottom")
    ax.legend(loc="upper right", ncols=3, bbox_to_anchor=(1.01, 1.095), frameon=False, fontsize=8,
              handlelength=.8, columnspacing=1.05)
    ax.tick_params(axis="both", length=0, pad=6)
    for edge in ax.spines.values():
        edge.set_visible(False)
    out = HERE / "figures/rainfall_rmse_gains.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def report():
    c = HERE / "comparison"
    receipt = read_json(c / "receipt.json")
    audit = read_json(HERE / "audit/asof.json")
    source = read_json(HERE / "claims/prepared/fresh_manifest.json")
    timestamps = read_json(HERE / "rain/timestamp_sample.json")
    assert timestamps["status"] == "PASS"
    checked = timestamps["checks"]
    freeze = read_json(HERE / "models/run_01/model_freeze.json")
    assert digest(HERE / "models/run_01/model_freeze.json") == receipt["binding"]["model_freeze"]
    params = HERE / "models/run_01/parameters.json"
    assert digest(params) == freeze["model_and_development_files_sha256"]["parameters.json"]
    all_fit = read_json(params)
    joint_fit = all_fit[BOTH]
    weather = read_json(HERE / "rain/receipt.json")
    assert digest(HERE / "rain/receipt.json") == receipt["binding"]["rain_receipt"]
    first_climate = pd.Timestamp(weather["split_files"]["train"]["climate_day_min"]).strftime("%B %Y")
    cov = pd.read_csv(HERE / "audit/coverage.csv").set_index("split")
    fresh = pd.read_csv(c / "fresh_metrics.csv")
    val = pd.read_csv(c / "validation_metrics.csv")
    selected = pd.read_csv(c / "validation_selected_fresh.csv").set_index("model")
    groups = pd.read_csv(c / "fresh_groups.csv")
    verify(c, receipt, audit, cov, fresh)
    fresh = fresh.set_index(["model", "arm"])
    val = val.set_index(["model", "arm"])
    assert set(val.index) == set(fresh.index) and len(val) == len(fresh) == 12
    draw_rainfall_gains(fresh)
    both = fresh.xs(BOTH, level="arm")
    baseline = fresh.xs("none", level="arm")
    gains = baseline.rmse - both.rmse
    n = int(receipt["fresh_n"])
    best = both.rmse.idxmin()
    bestrow = both.loc[best]
    ranked = compare_ranked(both)
    warm = cov.loc["fresh"]
    lower = gains[gains > .005].index
    higher = gains[gains < -.005].index
    tied = gains[abs(gains) <= .005].index
    if len(lower) == len(MODELS):
        rainfall_result = "Adding both windows lowered 2024 RMSE for all three models."
    elif len(higher) == len(MODELS):
        rainfall_result = "Adding both windows raised 2024 RMSE for all three models."
    else:
        clauses = [(lower, "lowered RMSE for"), (higher, "raised RMSE for"),
                   (tied, "left RMSE unchanged to the cent for")]
        effects = [verb + " " + model_list(ids) for ids, verb in clauses if len(ids)]
        rainfall_result = "On 2024 losses, adding both windows " + " and ".join(effects) + "."
    head_text = (f"{rainfall_result} {ranked} The paired comparison covers {n:,} "
                 "positive-payment claims from Florida’s 2024 loss year.")
    primary = []
    combined = []
    selections = []
    for m, name in MODELS.items():
        joint, base = both.loc[m], baseline.loc[m]
        primary.append([name, money(base.rmse, 2), money(joint.rmse, 2),
                        change(gains[m], 2), f"{100*gains[m]/base.rmse:+.2f}%",
                        money(joint.mae, 2), pct(joint.predicted_to_observed)])
        for a, arm in ARMS.items():
            v, f = val.loc[(m, a)], fresh.loc[(m, a)]
            combined.append([name, arm, money(v.rmse, 2), money(v.mae, 2), money(f.rmse, 2),
                             money(f.mae, 2), pct(f.predicted_to_observed)])
        chosen = selected.loc[m]
        assert np.isclose(chosen.validation_rmse, val.loc[m].rmse.min())
        assert np.isclose(chosen.rmse, fresh.at[(m, chosen.arm), "rmse"])
        selections.append([name, ARMS[chosen.arm], money(chosen.validation_rmse, 2), money(chosen.rmse, 2)])
    primary_table = table(["Model", "No rain RMSE", "Both RMSE", "RMSE gain", "Gain (%)",
                           "Both MAE", "Predicted / observed"], primary, "2024 matched claims · dollars per claim")
    all_table = table(["Model", "Rain", "Validation RMSE", "Validation MAE", "2024 RMSE", "2024 MAE",
                       "2024 predicted / observed"], combined, "All twelve prespecified model and rainfall combinations")
    selection_table = table(["Model", "Validation choice", "Validation RMSE", "2024 RMSE"], selections,
                            "Rainfall window chosen within each model using validation RMSE")
    totals_text = (f"With both windows, the {MODELS[best]} predicted {total(bestrow.predicted_total)} across "
                   f"the matched claims against {total(bestrow.observed_total)} observed "
                   f"({pct(bestrow.predicted_to_observed)}).")
    retrospective_model, retrospective_arm = fresh.rmse.idxmin()
    overall = fresh.loc[(retrospective_model, retrospective_arm)]
    if retrospective_arm == "none":
        lowest_arm = "without rainfall"
    else:
        lowest_arm = "with " + ARMS[retrospective_arm] + " rainfall"
    maewin = both.mae.idxmin()
    overall_text = (f"Across all twelve frozen forecasts, the lowest observed 2024 RMSE was "
                    f"{money(overall.rmse, 2)} for the {MODELS[retrospective_model]} {lowest_arm}. "
                    f"This ranking is descriptive. Among the three both-window models, the "
                    f"{MODELS[maewin]} had the lowest MAE ({money(both.at[maewin,'mae'],2)}) "
                    f"and predicted {pct(both.at[maewin,'predicted_to_observed'])} of observed dollars.")
    decomp = pd.read_csv(HERE / "audit/adjustment_decomposition.csv").set_index("arm")
    np.testing.assert_allclose(decomp.selected_weight_rmse.reindex(ARMS),
                               fresh.loc["adjustment"].rmse.reindex(ARMS),rtol=1e-12)
    fixed = decomp.loc[BOTH]
    longer = decomp.loc["72h"]
    decomp_text = (f"The simpler adjustment’s both-window RMSE fell by {money(fixed.full_procedure_gain, 2)}. "
                   f"A post-score diagnostic reapplied its no-rain correction weight ({fixed.reference_weight:.2f}) "
                   f"to the fitted both-window model. At that fixed weight, RMSE was "
                   f"{money(fixed.rain_arm_at_reference_weight_rmse, 2)}, a signed gain of "
                   f"{change(fixed.gain_with_weight_held_fixed, 2)} relative to the no-rain arm. "
                   f"Using the validation-selected weight ({fixed.selected_weight:.2f}) on the same fit "
                   f"then lowered RMSE by {money(fixed.extra_gain_from_selected_weight_on_that_arm,2)}. "
                   f"For the 72-hour-only arm, the corresponding gains were "
                   f"{change(longer.gain_with_weight_held_fixed, 2)} at fixed weight and "
                   f"{change(longer.extra_gain_from_selected_weight_on_that_arm, 2)} from varying the weight. "
                   f"This calculation reused frozen forecasts without refitting. The observed improvement depends "
                   f"on how strongly the model applied its correction.")
    val_winner = val.xs(BOTH, level="arm").rmse.idxmin()
    month = groups.query("grouping == 'loss_month' and model == @best").nlargest(2, "n")
    month_text = " and ".join(pd.Timestamp(str(x) + "-01").strftime("%B") for x in month.group)
    nmonth = int(month.n.sum())

    event = groups.query("grouping == 'event_designation'").set_index(["group", "model"])
    event_rows = []
    for e in sorted(event.index.get_level_values("group").unique(), key=lambda e: -event.at[(e,best), "n"]):
        er = event.loc[e]
        lowest = er.both_rmse.idxmin()
        leading = er.index[er.both_rmse.round(2) == round(er.at[lowest, "both_rmse"], 2)]
        leader_names = model_list(leading) if len(leading) < 3 else "All three"
        event_rows.append([label_event(e), f"{int(er.at[best, 'n']):,}", pct(er.at[best, 'n']/n),
                           *[change(er.at[m, "baseline_rmse"] - er.at[m, "both_rmse"], 2) for m in MODELS],
                           leader_names, money(er.at[lowest, "both_rmse"], 2)])
    best_events = event.xs(best, level="model")
    driver = best_events.baseline_minus_both_sse.abs().idxmax()
    delta_sse = best_events.at[driver, "baseline_minus_both_sse"]
    direction = "a reduction" if delta_sse >= 0 else "an increase"
    contribution = abs(delta_sse) / baseline.at[best, "sse"]
    event_text = (f"For the {MODELS[best]}, {label_event(driver)} contributed the largest absolute change "
                  f"in squared error from adding rainfall. That event alone accounted for {direction} equal "
                  f"to {pct(contribution)} of the model’s total no-rain squared error across all matched 2024 claims.")
    event_table = table(["Recorded event", "Claims", "Share", "Gamma gain", "Hybrid gain",
                         "Adjustment gain", "Lowest both-window RMSE¹", "RMSE"], event_rows,
                        "Fresh RMSE gain within each event · positive values favor both windows")
    tails = groups.query("grouping == 'training_threshold'").set_index(["group", "model"])
    mset = tails.xs("P99 and above")
    upper = mset.loc[best]
    p90, p99 = receipt["thresholds"]["p90"], receipt["thresholds"]["p99"]
    frac_upper = upper.n * upper.both_rmse**2 / bestrow.sse
    tail_rows = []
    for b in ["Below P90", "P90 to below P99", "P99 and above"]:
        t = tails.loc[b]
        tail_rows.append([b, f"{int(t.at[best,'n']):,}",
                          *[change(t.at[m, "baseline_rmse"] - t.at[m, "both_rmse"], 2) for m in MODELS]])
    tail_table = table(["Training payment band", "2024 claims", "Gamma gain", "Hybrid gain", "Adjustment gain"],
                       tail_rows, "Fresh RMSE gain by observed payment band")
    share = pct(upper.n/n)
    tail_text = (f"The matched training 90th and 99th percentiles were {money(p90,2)} and {money(p99,2)}. "
                 f"In 2024, {int(upper.n):,} claims reached or exceeded the latter threshold ({share}). "
                 f"These claims supplied {pct(frac_upper)} of the both-window {MODELS[best]}’s total squared error. "
                 f"The model underpredicted {int(upper.both_under_n):,} of them. "
                 f"Payment bands describe realized outcomes and serve only to interpret error.")
    coverage_rows = []
    for k, name in PERIODS.items():
        r = cov.loc[k]
        coverage_rows.append([name, f"{int(r.positive_records):,}", f"{int(r.matched_records):,}",
                              pct(r.matched_fraction), f"{int(r.covered_counties):,}", f"{int(r.stations):,}"])
    coverage_table = table(["Loss period", "Positive records", "Matched records", "Share retained", "Counties", "Stations"],
                           coverage_rows, "Eligibility before and after the common spatial, timing and bulletin requirements")
    for split in ("fresh", "validation"):
        assert digest(HERE / "rain" / f"claims_{split}.parquet") == weather["split_files"][split]["sha256"]
    fresh_stations = pd.read_parquet(HERE / "rain/claims_fresh.parquet", columns=["station", "rain_eligible"])
    val_stations = pd.read_parquet(HERE / "rain/claims_validation.parquet", columns=["station", "exclusion_reason"])
    assigned = fresh_stations.loc[fresh_stations.rain_eligible, "station"]
    assert len(assigned) == n
    tampa = int(assigned.eq("TPA").sum())
    absent = val_stations.query("exclusion_reason == 'missing_full_day_report'")
    pensacola = int(absent.station.eq("PNS").sum())
    on_loss = int(warm.original_claim_losses_on_last_rain_day)
    exclusions = pd.read_csv(HERE / "audit/exclusions.csv")
    top = exclusions.query("split == 'fresh' and reason != 'eligible'").nlargest(3, "n")
    reason_labels = {"invalid_intake": "opening date inconsistent with loss or snapshot",
                     "station_beyond_100km": "reference station farther than 100 km",
                     "unknown_county": "unrecognized county",
                     "prearchive_window": "window preceding the archive",
                     "opening_after_partition_cutoff": "opening after the partition cutoff",
                     "missing_full_day_report": "at least one missing qualifying daily report",
                     "not_available_by_intake": "report issued too late"}
    causes = ", ".join(f"{reason_labels.get(str(r.reason),str(r.reason).replace('_',' '))} ({int(r.n):,})"
                       for r in top.itertuples())
    freshexcl = int(warm.positive_records - warm.matched_records)
    exclusions_text = (f"Among the {freshexcl:,} omitted 2024 positive-payment claims, the largest recorded "
                       f"exclusion categories were {causes}." if freshexcl else
                       "Every positive 2024 source record met the common matching requirements.")
    sources = " · ".join(link(p,t) for p,t in [
        ("protocol.json","Study protocol"), ("models/design.json","Model specifications"),
        ("claims/prepared/feature_checks.json","Claim feature checks"), ("rain/methodology.json","Weather rules"),
        ("audit/asof.json","Independent issuance audit"), ("rain/timestamp_sample.json","Raw issue-time audit"), ("audit/coverage.csv","Cohort counts"),
        ("audit/exclusions.csv","Exclusions"), ("audit/coverage_month.csv","Coverage by month"),
        ("models/run_01/model_freeze.json","Model freeze"), ("models/run_01/validation_replay.json","Validation replay"),
        ("models/run_01/fresh/prediction_receipt.json","Forecast commitment"), ("comparison/receipt.json","Scoring receipt"), ("audit/fresh_scores.json","Independent metric verification"),
        ("audit/adjustment_decomposition.csv","Fixed-weight diagnostic"), ("explain_adjustment.py","Diagnostic code"),
        ("comparison/validation_metrics.csv","Validation metrics"), ("comparison/fresh_metrics.csv","Fresh metrics"),
        ("comparison/validation_selected_fresh.csv","Validation selections"), ("comparison/fresh_groups.csv","Subgroup metrics"),
        ("comparison/paired_fresh.parquet","Paired observations and forecasts"), ("report.py","Report source")])
    external = {
        "fema": link("https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3","OpenFEMA claims v3"),
        "nws": link("https://www.weather.gov/box/product_descriptions","NWS climate-day definition"),
        "iem": link("https://mesonet.agron.iastate.edu/wx/afos/","Iowa Environmental Mesonet archive"),
        "helene": link("https://agents.floodsmart.gov/sites/default/files/bulletins/W-24011/w-24011.pdf","FEMA Helene bulletin"),
        "milton": link("https://agents.floodsmart.gov/sites/default/files/bulletins/W-24016/w-24016.pdf","FEMA Milton bulletin")}
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rainfall at claim intake and Florida flood insurance payments</title><style>
:root{{--ink:#152b3a;--quiet:#465b64;--teal:#075e62;--line:#c9d5d6}}
*{{box-sizing:border-box}}body{{margin:0;background:#fff;color:var(--ink);font:17px/1.55 system-ui,sans-serif}}
main{{max-width:1110px;margin:auto;padding:50px clamp(16px,4vw,55px) 70px}}header{{border-top:5px solid var(--teal);padding-top:20px}}
h1,h2{{font:normal 2.8rem/1.09 Georgia,serif;margin:.2em 0 .4em;letter-spacing:-.025em}}h2{{font-size:1.85rem;margin:1.3em 0 .45em}}
p{{margin:.58em 0;max-width:88ch}}.lead{{font-size:1.24rem;line-height:1.45;max-width:75ch}}.context,small,.note{{color:var(--quiet)}}.context{{margin:0;font-weight:600}}
a{{color:#005d78;text-underline-offset:.18em}}.scroll{{overflow-x:auto;margin:16px 0}}table{{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums;line-height:1.3}}
caption{{text-align:left;color:var(--quiet);font-size:.84rem;margin:0 0 6px}}td,th{{padding:9px 7px;text-align:right;border-bottom:1px solid var(--line)}}
th:first-child{{text-align:left}}tbody th{{font-weight:550}}thead th{{color:white;background:#244754}}tbody tr:nth-child(even){{background:#f1f5f5}}td{{white-space:nowrap}}
figure{{margin:1.2em 0 1.5em;max-width:880px}}figure img{{width:100%;height:auto}}figcaption{{font-size:.9rem;color:var(--quiet)}}footer{{margin-top:28px;border-top:1px solid var(--line);font-size:.92rem}}.sources{{line-height:1.9}}
@media(max-width:650px){{main{{padding-top:20px}}h1{{font-size:2.2rem}}}}
@media print{{main{{max-width:none;padding:.2in}}body{{font-size:10pt}}h1{{font-size:24pt}}h2{{font-size:16pt;break-after:avoid}}
td,th{{padding:4px}}table{{font-size:8pt}}tr{{break-inside:avoid}}.scroll{{overflow:visible}}}}
</style></head><body><main>
<header><p class="context">Florida NFIP · Fresh loss year 2024</p><h1>Rainfall at claim intake and flood insurance payments</h1>
<p class="lead">{head_text}</p></header>
<section><h2>What changed when rainfall entered the forecast?</h2>
<p>Each model estimated the conditional mean of an observed positive building payment. Every error below is in constant 2025 US dollars. The primary measure, root mean squared error (RMSE), gives larger misses more weight. A positive gain is the matched no-rain RMSE minus the both-window RMSE. Mean absolute error (MAE) weights each dollar of error equally.</p>
{primary_table}<p>{overall_text}</p><p>{totals_text} The predicted-to-observed ratio compares total dollars on this cohort. A ratio of 100% indicates agreement in aggregate and can coexist with large claim-level errors.</p></section>
<section><h2>Rain observed and issued before intake</h2>
<p>OpenFEMA gives the day the claim was opened in the system. Each county was assigned the nearest of 17 Florida airport climate sites to its Census representative point, with a 100 km limit. The 24-hour exposure is the rain recorded over one completed local standard-time day. The 72-hour exposure adds the preceding two full days at that same station. Rain is measured in millimetres, with 25.4 mm per inch and trace amounts recorded as zero measurable mm.</p>
<p>The final measurement day is the earlier of the loss day and two calendar days before opening. For a June 10 loss opened June 10, the 24-hour total is June 8 and the three-day total covers June 6–8. If that loss opens June 12, the windows can end June 10. Consequently these are completed station-day windows near loss. A claim with no qualifying three-day record was omitted even from the no-rain model.</p>
<p>The archive supplied original NWS daily climate bulletins. Each selected full-day report had to be uncorrected and unambiguous. The later of the header and body issue times, plus a one-hour allowance, had to precede 00:00 UTC on opening day. This cutoff precedes local midnight in both Florida time zones. The independent audit verified all {int(audit['rows_verified']):,} matched rows across periods, with {int(audit['distinct_bulletins']):,} contributing bulletins and {int(audit['raw_bulletins_independently_parsed']):,} raw rainfall amounts independently reparsed. A second audit re-decoded {int(checked['sampled_bulletins']):,} issue timestamps across {int(checked['source_archives']):,} archives, including {int(checked['climate_to_issue_month_rollover']):,} month boundaries. All matched. Even the latest qualifying fresh report cleared the one-hour allowance with {warm.min_publication_buffer_beyond_one_hour:.1f} hours to spare before its cutoff. Individual insurers’ receipt times are unavailable. {external['nws']} · {external['iem']}.</p>
{coverage_table}<p>Florida had {source['all_loss_records']:,} published claim records for losses in 2024, including {source['positive_loss_records']:,} with positive observed building payments. {exclusions_text} The first matched training window ended in {first_climate}. Pensacola accounted for {pensacola:,} of the {len(absent):,} validation claims excluded for missing daily reports. {link('audit/exclusions.csv','All exclusion counts')}.</p>
<p>In 2024, {tampa:,} matched claims ({pct(tampa/n)}) shared the Tampa station. The median county-to-station distance was {warm.median_station_distance_km:.1f} km. The window ended on the loss day for {on_loss:,} claims ({pct(on_loss/n)}) and earlier for {int(warm.original_claim_losses_after_last_rain_day):,}. Median rainfall was {warm.p50_24h_mm:.1f} mm over 24 hours and {warm.p50_72h_mm:.1f} mm over 72 hours. Geographic coverage and loss-day timing both influence which rain exposures these models can learn.</p></section>
<section><h2>Validation and the fresh loss year</h2>
<p>Model fitting used matched 2000–2018 losses with openings before 2019. Model selection used 2019–2020 losses with openings before 2024. The previously examined 2021–2023 test set played no role. All twelve model specifications and fitted parameters were frozen. Saved validation predictions were replayed before the twelve fresh forecast vectors were computed and committed. The scorer then joined those forecasts to the 2024 outcomes. All models within each period used the same claim IDs.</p>
<p>Each rainfall arm refit the penalized Gamma GLM with a log link. The neural hybrid learned a multiplicative correction to that arm’s Gamma prediction using eight tanh hidden units. Its correction was bounded between one-half and two, and validation RMSE selected the checkpoint, including the initial Gamma prediction. The simpler comparator learned a penalized log-linear correction using the Gamma forecast, nominal coverage, policy count, condominium type and the arm’s rainfall. Validation chose how much of that correction to apply. Rain predictors used log(1 + mm) and training scaling. Contract coverage used nominal dollars throughout. For both windows, validation selected neural update {int(joint_fit['hybrid']['selected_update']):,} (seed {joint_fit['hybrid']['seed']}) and retained {pct(joint_fit['adjustment']['weight'])} of the simpler model’s log correction, compared with {pct(all_fit['none']['adjustment']['weight'])} in its no-rain arm. The within-model comparison measures the full fitted procedure, including these validation choices.</p>
<figure><img src="figures/rainfall_rmse_gains.png" alt="Fresh RMSE gain relative to no rain for each model and each rainfall window. Positive values indicate lower error. The 24-hour feature increased error slightly for all three models. Only the simpler adjustment improved with the longer window."><figcaption>Points to the right of zero indicate lower fresh RMSE. All comparisons use the same {n:,} claims. A complete 72-hour total includes its final 24 hours.</figcaption></figure>
{all_table}<p>The {MODELS[val_winner]} had the lowest both-window validation RMSE ({money(val.at[(val_winner,BOTH),'rmse'],2)}). The main comparison above was specified for both windows before scoring. The secondary comparison below uses the rainfall choice that minimized validation RMSE within each family.</p>{selection_table}<p>{decomp_text} {link('audit/adjustment_decomposition.csv','Fixed-weight results')}.</p></section>
<section><h2>Storms and the largest payments</h2>
<p>{month_text} together contributed {nmonth:,} of the matched 2024 claims ({pct(nmonth/n)}). FEMA’s designated Florida events were FL0124 for Helene and FL0224 for Milton. Claims without a designation remain a separate group. Predictions did not use storm designations. {external['helene']} · {external['milton']}.</p>
{event_table}<p class="note"><small>¹ Best both-window RMSE in each event, with ties to the displayed cent. Subgroup gains use separate no-rain baselines and cannot be added across rows.</small></p><p>{event_text}</p>
<p>{tail_text}</p>{tail_table}
<p>Floodwater can come from storm surge, river flooding or local runoff. A county’s airport rainfall can miss the insured property’s precipitation and conveys no direct measurement of surge, flood depth or policy-specific damage. These observational comparisons measure predictive differences in one storm-dominated year. Claims from the same storm share conditions, so their number overstates the number of independent weather events.</p></section>
<section><h2>What an insurer could know at intake</h2>
<p>The opening day and as-issued weather enforce a conservative timing rule for the rainfall predictors. OpenFEMA’s November 16, 2026 snapshot supplies retrospective policy fields, building characteristics and payments. Corrections to policy information and earlier training outcomes may have occurred after their respective historical cutoffs. The source supplies no corresponding intake-time snapshots. Loss-year CPI was used only to express observed payments in 2025 dollars.</p>
<p>All 2024 loss dates precede the extract by over 22 months. The recorded amounts can still develop after extraction, particularly for late openings. Zero, negative and missing payments fall outside the positive-severity target. The comparison does not estimate whether a reported loss will produce a building payment, or the total uninsured economic loss. {external['fema']} · {link('claims/prepared/fresh_manifest.json','Claim vintage and runout')}.</p></section>
<footer><h2>Data and reproducibility</h2><p>The forecast freeze and scoring receipt identify the checked inputs and model outputs by SHA-256 digest. This report independently recomputed all twelve fresh RMSEs, MAEs and aggregate ratios from their paired observations and predictions. The model specifications and validation choices were fixed before the fresh score was opened.</p><p class="sources">{sources}</p></footer>
</main></body></html>"""
    out = HERE / "report.html"
    tmp = out.with_suffix(".html.partial")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out)


if __name__ == "__main__":
    report()
