"""Diagnose the frozen 2025 payment gate from published predictions and bound intake features."""
from collections import Counter
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
PRIOR = PROJECT / "section4_large_claims"
PREP = PRIOR / "claims/prepared"
COMP = PRIOR / "comparison"
MODEL = PRIOR / "models/run_01"
SCHEMA = PROJECT / "section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/artifacts/preprocessing_manifest.json"
CLASSES = ["TP", "FP", "FN", "TN"]
NAMES = dict(TP="Flagged large", FP="Flagged below threshold", FN="Missed large", TN="Unflagged below threshold")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(got, expected):
    if not math.isclose(got, expected, rel_tol=1e-11, abs_tol=0.002):
        raise ValueError(f"Mismatch: {got} vs {expected}")


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(cols, rows):
    head = "".join(f'<th scope="col">{escape(str(v))}</th>' for v in cols)
    body = "".join('<tr>' + ''.join(f'<td>{escape(str(v))}</td>' for v in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def dollars(v):
    return f'${v:,.0f}' if v >= 0 else f'−${-v:,.0f}'


def odds(p):
    return math.log(p) - math.log1p(-p)


def assemble():
    manifest = read(PREP / 'fresh_manifest.json')
    receipt = read(COMP / 'receipt.json')
    freeze = read(MODEL / 'model_freeze.json')
    for name, expected in manifest['input_sha256'].items():
        assert sha(PREP / name) == expected, name
    for name, expected in receipt['outputs'].items():
        assert sha(COMP / name) == expected, name
    assert sha(MODEL / 'model_freeze.json') == receipt['binding']['model_freeze.json']
    assert sha(MODEL / 'tail_parameters.json') == freeze['files_sha256']['tail_parameters.json']
    params = read(MODEL / 'tail_parameters.json')
    xform = params['transform']
    coef = dict(zip(params['active'],params['risk']['coef'],strict=True))
    beta = coef['log_baseline'] / xform['scales'][0]
    results = read(COMP / 'results.json')
    cutoff, q = results['threshold'], results['risk_gate_threshold']
    meta = pq.read_table(PREP / 'metadata_fresh.parquet').to_pylist()
    pairs = pq.read_table(COMP / 'paired_fresh.parquet').to_pylist()
    matrix = np.load(PREP / 'X_fresh.npy', allow_pickle=False)
    ids = np.load(PREP / 'id_fresh.npy', allow_pickle=False).tolist()
    assert ids == [r['id'] for r in pairs] == [r['id'] for r in meta]
    assert len(set(ids)) == len(ids)
    names = read(SCHEMA)['feature_names']
    assert matrix.shape == (len(ids),len(names))

    def decode(x, field):
        prefix = field+'_'
        hit = [name[len(prefix):] for i,name in enumerate(names) if name.startswith(prefix) and x[i] == 1]
        assert len(hit) <= 1
        return hit[0] if hit else 'reference/unsupported'

    rows = []
    for z, m, vector in zip(pairs, meta, matrix, strict=True):
        for col in ['countyCode','dateOfLoss','openDate','asOfDate']:
            assert z[col] == m[col]
        assert m['intake_valid'] and m['loss_year']==2025
        count, cover = m['policyCount'], m['coverage_nominal']
        code = m['condominiumCoverageTypeCode'] or ''
        assert count >= 1 and cover >= 0
        cont = [math.log(z['baseline']), math.log1p(cover), math.log(count)]
        scaled = [(a-c)/s for a,c,s in zip(cont,xform['centers'],xform['scales'],strict=True)]
        inputs = dict(zip(['log_baseline','log1p_coverage_nominal','log_policy_count'],scaled,strict=True))
        inputs.update({f'condo_{k}': int(code==k) for k in 'UAHL'})
        inputs.update(condo_unknown=int(code not in ('N','U','A','H','L')),
                      occupancy_nonresidential=int(m['occupancy_group']=='nonresidential'))
        logit = params['risk']['intercept']+math.fsum(v*inputs[k] for k,v in coef.items())
        probability = 1/(1+math.exp(-logit))
        assert abs(probability-z['tail_probability']) < 1e-12
        flagged, large = probability >= q, z['observed'] > cutoff
        assert flagged == z['high_risk'] == z['raised'] and large == z['large_observed']
        label = ('T' if flagged==large else 'F')+('P' if flagged else 'N')
        delta = z['adjusted']-z['baseline']
        residual = z['observed']-z['baseline']
        adj_error = residual-delta
        sse_change = delta*(delta - 2*residual)
        check(sse_change,z['squared_error_change'])
        rows.append(dict(group=label,coverage_dollars=cover,policy_count=count,condo_code=code,
                         occupancy=m['occupancy_group'],encoded_rated_zone=decode(vector,'ratedFloodZone'),
                         baseline=z['baseline'],adjusted=z['adjusted'],observed=z['observed'],
                         tail_probability=probability,margin_from_gate_pp=100*(probability-q),
                         baseline_at_gate_holding_other_intake_fields_fixed=z['baseline']*math.exp((odds(q)-logit)/beta),
                         original_residual=residual,adjusted_residual=adj_error,uplift=delta,
                         squared_error_change=sse_change,improved=abs(adj_error)<abs(residual),
                         worsened=abs(adj_error)>abs(residual),crossed_above_actual=residual>0>adj_error))
    counts = Counter(r['group'] for r in rows)
    assert counts==dict(TP=15,FP=55,FN=6,TN=236)
    check(math.fsum(r['squared_error_change'] for r in rows),results['summary']['sse_change'])
    check(math.fsum(r['uplift'] for r in rows),results['added_dollars'])
    return rows, results


def aggregate(rows):
    n=len(rows)
    def vals(field):
        return [x[field] for x in rows]
    def count(test):
        return sum(test(x) for x in rows)
    return dict(n=n,baseline_under=count(lambda x:x['original_residual']>0),
                baseline_over=count(lambda x:x['original_residual']<0),raised=count(lambda x:x['uplift']>0),
                improved=count(lambda x:x['improved']),worsened=count(lambda x:x['worsened']),
                overshot=count(lambda x:x['crossed_above_actual']),median_probability=median(vals('tail_probability')),
                probability_min=min(vals('tail_probability')),probability_max=max(vals('tail_probability')),
                median_baseline=median(vals('baseline')),median_observed=median(vals('observed')),
                median_coverage=median(vals('coverage_dollars')),single_policy=count(lambda x:x['policy_count']==1),
                condo_association=count(lambda x:x['condo_code']=='A'),nonresidential=count(lambda x:x['occupancy']=='nonresidential'),
                sum_uplift=math.fsum(vals('uplift')),sum_baseline_residual=math.fsum(vals('original_residual')),
                sum_sse_change=math.fsum(vals('squared_error_change')),
                baseline_rmse=math.sqrt(math.fsum(x*x for x in vals('original_residual'))/n),
                adjusted_rmse=math.sqrt(math.fsum(x*x for x in vals('adjusted_residual'))/n))


def main():
    rows, result = assemble()
    by = {k:[r for r in rows if r['group']==k] for k in CLASSES}
    metrics = {k:aggregate(rs) for k,rs in by.items()}
    fp,tp,fn,tn=(metrics[x] for x in ['FP','TP','FN','TN'])
    multi=aggregate([r for r in by['FP'] if r['policy_count']>1])
    assert multi['n']==multi['condo_association']
    named=[]
    for group in ['FN','FP']:
        labels=sorted(by[group],key=lambda x:-x['observed'])
        named.extend(dict(case=f'{group}-{j:02d}',**r) for j,r in enumerate(labels,1))
    csv_out(OUT/'errors_2025.csv',named)
    csv_out(OUT/'groups_2025.csv',[dict(group=k,**metrics[k]) for k in CLASSES])
    gated = fp['n']+tp['n']
    actual_large = fn['n']+tp['n']
    precision = tp['n']/gated
    recall = tp['n']/actual_large
    p0 = actual_large/len(rows)
    grp_table=table(['Frozen rule and payment','Claims','Median predicted risk','Median hybrid forecast','Median observed payment',
                     'Forecasts improved / worsened','Change in squared error (billion $²)'],
                    [[NAMES[k],s['n'],f"{s['median_probability']:.2%}",dollars(s['median_baseline']),dollars(s['median_observed']),
                      f"{s['improved']} / {s['worsened']}",f"{s['sum_sse_change']/1e9:+,.2f}"] for k,s in metrics.items()])
    profile_table=table(['Group','One insured unit','Condo association','Nonresidential','Median building coverage','Baseline below observed','Signed baseline shortfall'],
                    [[NAMES[k],s['single_policy'],s['condo_association'],s['nonresidential'],dollars(s['median_coverage']),
                      s['baseline_under'],dollars(s['sum_baseline_residual'])] for k,s in metrics.items()])
    missed_table=table(['Case','Occupancy','Coverage','Hybrid forecast','Risk','Distance below gate (pp)','Observed payment','Missed dollars'],
                    [[r['case'],r['occupancy'].title(),dollars(r['coverage_dollars']),dollars(r['baseline']),f"{r['tail_probability']:.2%}",
                      f"{-r['margin_from_gate_pp']:.2f}",dollars(r['observed']),dollars(r['original_residual'])] for r in named if r['group']=='FN'])
    q=result['risk_gate_threshold'];u=result['threshold']
    denominator=len(rows)
    worst=max(by['FP'],key=lambda r:r['squared_error_change'])
    fn_max=next(r for r in named if r['group']=='FN')
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Where the 2025 large-claim gate failed</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#152b3a;background:#fdfefd;font:17px/1.58 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:45px clamp(16px,4vw,54px) 60px}}
h1,h2{{font-family:Georgia,serif;line-height:1.18;color:#13474b}}h1{{font-size:2.45rem;margin:10px 0 14px}}h2{{font-size:1.55rem;margin:34px 0 8px}} p{{max-width:90ch;margin:8px 0}}header{{border-top:5px solid #176966;padding-top:17px}}
.context,small{{color:#495f6b}}.lead{{font-size:1.16rem}}.scroll{{overflow-x:auto;margin:14px 0}}table{{border-collapse:collapse;width:100%;font-size:.92rem;font-variant-numeric:tabular-nums}}
th,td{{padding:8px 10px;border-bottom:1px solid #cad6d5;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}thead{{background:#e9f3ef}}a{{color:#006668}}footer{{margin-top:30px;border-top:1px solid #cad6d5;padding-top:9px}}@media(max-width:600px){{h1{{font-size:2rem}}}}
</style></head><body><main>
<header><p class="context">Florida NFIP · Diagnostic of the original 2025 forecasts</p><h1>Where the large-claim gate failed</h1>
<p class="lead">Of the 55 flagged claims below the large-payment threshold, {fp['baseline_over']} already had hybrid forecasts above their observed payments. The rule raised them further. Six large claims passed through without an increase, leaving {dollars(fn['sum_baseline_residual'])} of underprediction on those claims alone.</p></header>
<h2>Which claims did the gate find?</h2>
<p>The training-defined gate flagged an intake estimate at or above {q:.2%} for a building payment above {dollars(u)}. Every flagged 2025 case received a positive increase. The gate identified {tp['n']} of {actual_large} large payments ({recall:.1%} recall). Of {gated} flags, {tp['n']} were large ({precision:.1%} precision), compared with {p0:.1%} across all {denominator} claims. This was a {precision/p0:.2f}-fold enrichment. The cutoff was the historical 80th percentile of predicted risk, so flagged claims could have probabilities well below 50%.</p>
{grp_table}<p><small>Improvement means a strictly smaller absolute claim error after raising the baseline. Positive change in squared error means worse performance. Unflagged claims kept their original forecasts. Dollar amounts are in 2025 US dollars, as observed in the November 16, 2026 FEMA extract.</small></p>
<h2>Why most of the added dollars went to the wrong claims</h2>
<p>The {fp['n']} false positives received {dollars(fp['sum_uplift'])} of the {dollars(result['added_dollars'])} total increases. Among the {fp['baseline_under']} that were originally underpredicted, {fp['improved']} improved and one overshot the payment enough to increase error. That left {fp['worsened']} false positives with larger errors. The {tp['n']} true positives saved {abs(tp['sum_sse_change'])/1e9:.2f} billion squared dollars, while the false positives added {fp['sum_sse_change']/1e9:.2f} billion.</p>
<p>Multi-unit condominium associations accounted for {multi['n']} of the false positives, {dollars(multi['sum_uplift'])} of their increases, and {multi['sum_sse_change']/fp['sum_sse_change']:.1%} of their net increase in squared error. For the largest deterioration, {worst['policy_count']} insured units and {dollars(worst['coverage_dollars'])} of building coverage accompanied a baseline of {dollars(worst['baseline'])}. The rule raised it by {dollars(worst['uplift'])}, while the building payment was {dollars(worst['observed'])}. Coverage and insured-unit count describe potential exposure. The extent of damage remained unknown at intake.</p>
{profile_table}<p><small>Condominium association uses source code A. The policy-count field counts insured units on an association policy. Signed shortfall equals observed minus predicted across the group. <a href="../../provenance/data_dictionary.csv">FEMA field definitions in the project</a>.</small></p>
<h2 id="six-misses">Why six large payments fell below the gate</h2>
<p>All six misses had one insured unit and non-condominium coverage (code N). Three were residential and three were nonresidential. Their baseline predictions ranged from {dollars(min(r['baseline'] for r in by['FN']))} to {dollars(max(r['baseline'] for r in by['FN']))}, below the {dollars(tp['median_baseline'])} median for flagged large claims. The risk model used the log baseline, coverage, unit count, condominium code and occupancy. Replaying its coefficients recovers the risk on every case. The highest missed score was {fn['probability_max']:.2%}, {100*(q-fn['probability_max']):.2f} percentage points below the gate. The largest missed payment reached its {dollars(fn_max['coverage_dollars'])} building coverage with an estimated exceedance risk of {fn_max['tail_probability']:.2%}.</p>
{missed_table}<p><small>Case labels are anonymous within this audit and ordered by payment for readability. Percentages and dollar amounts in the table are rounded. The CSV retains full precision.</small></p>
<h2>What this establishes about the rule</h2>
<p>The gate asked whether payment would exceed a fixed threshold. A large claim can already be overpredicted, and a smaller claim can still benefit from a higher forecast. The baseline was above the payment for {tp['baseline_over']} of the {tp['n']} flagged large claims and below it for {fp['baseline_under']} of the {fp['n']} flagged smaller claims. If the original shortfall is <i>r</i> and the positive increase is <i>d</i>, the change in squared error is <i>d</i>(<i>d</i> − 2<i>r</i>). This explains why a useful ranking for large payments could still raise portfolio RMSE.</p>
<p>The case profiles and observed errors describe this 2025 cohort. The public data lack an intake-time picture of property damage and original carrier field vintages. The payment labels may continue to develop. The 2025 audit provides no fitting, threshold choice, calibration or model-selection input to the replacement experiment.</p>
<footer><p><a href="errors_2025.csv">All 61 error cases</a> · <a href="groups_2025.csv">Exact four-group totals</a> · <a href="diagnose.py">Reproduce this diagnosis</a> · <a href="../../section4_large_claims/comparison/receipt.json">Original frozen comparison</a></p></footer>
</main></body></html>"""
    (OUT/'report.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    main()
