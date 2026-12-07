"""Render the targeting experiment after publication and independent outcome verification."""
import csv
import hashlib
import json
import math
from collections import Counter
from html import escape
from pathlib import Path

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
COMP = HERE/'comparison'
RUN = HERE/'models/run_01'
MODELS = {'baseline':'No-rain hybrid','old_adjusted':'Original large-claim rule','adjusted':'Retargeted rule'}
GROUPS = {'FP':'False positives', 'FN':'Missed large claims', 'TP':'Flagged large claims', 'TN':'Unflagged smaller claims'}
POLICIES = {'signed_all':'signed corrections to all eligible claims', 'up_all':'upward corrections wherever the hybrid was predicted to be low',
            'up_high_risk':'upward corrections for high predicted tail risk'}


def read(p):
    return json.loads(p.read_text())


def records(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def money(x, ndigits=2):
    x=float(x)
    return ('−' if x<0 else '')+f'${abs(x):,.{ndigits}f}'


def change(x, ndigits=2):
    return ('+' if float(x)>0 else '')+money(x,ndigits)


def pct(x):
    return f'{float(x):.2%}'


def compare(x, old, decimal=2):
    diff=float(x)-float(old)
    return 'unchanged' if diff==0 else f'{money(abs(diff),decimal)} '+('higher' if diff>0 else 'lower')


def pass_label(row):
    return 'Yes' if row['joint_pass']=='True' else 'No'


def gap_description(row):
    value=float(row['shortfall'])
    return 'over' if value<0 else 'under' if value>0 else 'exact'


def table(headers, body):
    head=''.join(f'<th scope="col">{escape(str(x))}</th>' for x in headers)
    trs=[]
    for row in body:
        cells=[f'<th scope="row">{escape(str(row[0]))}</th>']
        cells.extend(f'<td>{escape(str(x))}</td>' for x in row[1:])
        trs.append('<tr>'+''.join(cells)+'</tr>')
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def lookup(data, year, subset):
    rows={r['model']:r for r in data if int(r['year'])==year and r['subset']==subset}
    assert set(rows)==set(MODELS)
    return rows


def portfolio_table(views):
    return table(['Forecast','Predicted total','Absolute gap','Direction','Predicted / observed','RMSE','MAE'],
                 [[label,money(views[key]['predicted']),money(views[key]['abs_gap']),gap_description(views[key]),
                   pct(views[key]['predicted_ratio']),money(views[key]['rmse']),money(views[key]['mae'])] for key,label in MODELS.items()])


def link(path, label):
    assert (HERE/path).is_file(),path
    return f'<a href="{escape(path)}">{escape(label)}</a>'


def main():
    rec=read(COMP/'receipt.json')
    ver=read(HERE/'audit/scores.json')
    assert ver['status']=='PASS' and ver['comparison_receipt_sha256']==digest(COMP/'receipt.json')
    for file, expected in rec['outputs'].items():
        assert digest(COMP/file)==expected, file
    scores=records(COMP/'portfolio.csv')
    groups=records(COMP/'groups.csv')
    freeze=read(RUN/'model_freeze.json')
    val=records(RUN/'validation_grid.csv')
    val_base=next(x for x in val if x['policy']=='baseline')
    val_chosen=next(x for x in val if x['policy']==freeze['selected_policy'] and float(x['weight'])==freeze['selected_weight'])
    assert len(val)==10 and sum(x['policy']=='baseline' for x in val)==1
    cohorts=read(HERE/'claims/prepared/fresh_manifest.json')
    meta=cohorts['metadata']
    old_errors=records(HERE/'diagnosis/errors_2025.csv')
    diags={r['group']:r for r in records(HERE/'diagnosis/groups_2025.csv')}
    assert Counter(x['group'] for x in old_errors)=={'FP':55,'FN':6}
    paired={year:pq.read_table(COMP/f'paired_{year}.parquet').to_pylist() for year in (2025,2026)}
    for year,subset in [(2026,'All YTD'),(2025,'Retrospective full year')]:
        subset_rows=lookup(scores,year,subset)
        for key, r in subset_rows.items():
            records_year=paired[year]
            predicted=math.fsum(row[key] for row in records_year)
            actual=math.fsum(row['observed'] for row in records_year)
            rmse=math.sqrt(math.fsum((row[key]-row['observed'])**2 for row in records_year)/len(records_year))
            for x,column in [(predicted,'predicted'),(actual,'observed'),(abs(predicted-actual),'abs_gap'),(rmse,'rmse')]:
                assert math.isclose(x,float(r[column]),abs_tol=1e-6,rel_tol=1e-12)
    fresh=lookup(scores,2026,'All YTD')
    old=lookup(scores,2025,'Retrospective full year')
    cur,base,prior=fresh['adjusted'],fresh['baseline'],fresh['old_adjusted']
    old_new=old['adjusted']
    success=pass_label(cur)=='Yes'
    gapgain=float(cur['gap_reduction'])
    rmsechange=float(cur['rmse_change'])
    endword='passed' if success else 'failed'
    result=f"The retargeted rule {endword} the prespecified test on {cur['n']} Florida claims with 2026 losses."
    if gapgain==0:
        gapline='The absolute error in the total predicted payout was unchanged.'
    else:
        gapline=f"Compared with the no-rain hybrid, the absolute gap in predicted dollars {'shrank' if gapgain>0 else 'grew'} by {money(abs(gapgain))}."
    rmsetext='was unchanged' if rmsechange==0 else ('rose' if rmsechange>0 else 'fell')+f' by {money(abs(rmsechange))}'
    strength=(f"These observed payments support the retargeted correction for this year-to-date comparison."
              if success else "The no-rain hybrid remains the benchmark under the project's two-part criterion.")
    sens=[]
    for subset,label in [('All YTD','All positive paid claims'),('>=180 days open','At least 180 days since opening'),
                         ('Omit modal loss date','Omit '+rec['modal_loss_date']),('Contemporaneous CPI','Alternative price index')]:
        s=lookup(scores,2026,subset)['adjusted']
        sens.append([label,s['n'],money(s['observed'],0),money(s['abs_gap'],0),change(s['gap_reduction']),change(s['rmse_change']),pass_label(s)])
    sensitivity=table(['Fresh comparison','Claims','Observed total','Retargeted absolute gap','Gap reduction','RMSE change','Met both?'],sens)
    cases=[]
    for group,label in GROUPS.items():
        sub=lookup(groups,2025,group)['adjusted']
        prior_sub=lookup(groups,2025,group)['old_adjusted']
        rs=[x for x in paired[2025] if x['old_group']==group]
        improved=sum(abs(x['adjusted']-x['observed'])<abs(x['baseline']-x['observed']) for x in rs)
        assert len(rs)==int(sub['n'])==int(diags[group]['n'])
        cases.append([label,sub['n'],f"{sub['raised']} / {sub['lowered']} / {sub['unchanged']}",improved,
                      change(float(sub['predicted'])-float(lookup(groups,2025,group)['baseline']['predicted'])),
                      change(sub['rmse_change']),change(float(sub['rmse'])-float(prior_sub['rmse']))])
    fp_new=lookup(groups,2025,'FP')['adjusted']
    fn_new=lookup(groups,2025,'FN')['adjusted']
    followup=lookup(scores,2026,'>=180 days open')['adjusted']
    cases_table=table(['Original 2025 group','Claims','Raised / lowered / same','Closer than hybrid','Net dollars vs hybrid',
                       'RMSE change vs hybrid','RMSE change vs original rule'],cases)
    tailrows=[]
    for label in ['Realized large','At or below threshold']:
        present=[r for r in groups if r['year']=='2026' and r['subset']==label]
        if not present:continue
        levels=lookup(present,2026,label)
        r=levels['adjusted']
        tailrows.append([label,r['n'],r['raised'],r['lowered'],money(levels['baseline']['rmse']),money(r['rmse']),change(r['rmse_change'])])
    tailtable=table(['Observed payment band','Claims','Raised','Lowered','Hybrid RMSE','Retargeted RMSE','RMSE change'],tailrows)
    allocation=next(r for r in records(HERE/'audit/allocation.csv') if int(r['year'])==2026)
    assert math.isclose(float(allocation['retargeted_rmse']),float(cur['rmse']),rel_tol=1e-12)
    assert math.isclose(float(allocation['same_total']),float(cur['predicted']),rel_tol=1e-12)
    placement=compare(allocation['retargeted_rmse'],allocation['proportional_rmse'])
    winner=POLICIES[freeze['selected_policy']]
    selected_weight=pct(freeze['selected_weight'])
    selection='The prespecified lowest-RMSE fallback was used because no candidate preserved validation RMSE.' if freeze['fallback'] else 'Among candidates preserving validation RMSE, the smallest absolute aggregate-dollar gap determined the choice.'
    membership='passed both requirements' if freeze['both_validation_aims_met'] else 'missed the joint criterion'
    correction_detail=(f"For the selected policy, each forecast could move down as well as up, even in a year when the portfolio as a whole was underpredicted."
                       if freeze['selected_policy']=='signed_all' else 'The selected policy permitted increases and retained the hybrid forecast in ineligible cases.')
    fp=diags['FP'];fn=diags['FN'];tp=diags['TP']
    association=[r for r in old_errors if r['group']=='FP' and r['condo_code']=='A' and int(r['policy_count'])>1]
    sse_association=math.fsum(float(r['squared_error_change']) for r in association)
    open_maturity=meta['opening_to_snapshot']
    reasons=[]
    for bucket in ['abs_gap','rmse']:
        if bucket=='abs_gap':
            reasons.append(f"absolute gap {compare(old_new[bucket],old['baseline'][bucket])}")
        else: reasons.append(f"RMSE {compare(old_new[bucket],old['baseline'][bucket])}")
    files=' · '.join(link(p,l) for p,l in [
        ('protocol.json','Prespecified protocol'),('models/design.json','Model specification'),('models/run_01/model_freeze.json','Model freeze'),
        ('models/run_01/validation_grid.csv','Validation grid'),('models/run_01/validation_replay.json','Baseline replay'),('claims/prepared/fresh_manifest.json','Fresh cohort and follow-up'),
        ('claims/source/cpi.json','CPI conversion'),('comparison/portfolio.csv','Portfolio and sensitivity metrics'),
        ('comparison/groups.csv','Subgroup results'),('comparison/paired_2025.parquet','Paired 2025 forecasts'),
        ('comparison/paired_2026.parquet','Paired 2026 forecasts'),('comparison/receipt.json','Scoring receipt'),
        ('audit/scores.json','Independent score audit'),('audit/allocation.csv','Equal-total comparison'),('report.py','Report source')])
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Retargeting flood-claim payment forecasts</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#fdfefd;color:#1b3039;font:17px/1.55 system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:48px clamp(16px,4vw,54px) 66px}}header{{padding-top:17px;border-top:5px solid #176966}}
h1,h2{{font-family:Georgia,serif;line-height:1.16;color:#143e43}}h1{{font-size:clamp(2rem,4vw,3rem);margin:9px 0 14px}}
h2{{font-size:1.55rem;margin:35px 0 10px}} p{{max-width:90ch;margin:8px 0}}.context,.note{{color:#49646e}}.lead{{font-size:1.17rem}}
.scroll{{overflow-x:auto;margin:14px 0}} table{{border-collapse:collapse;width:100%;font-size:.93rem;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 11px;border-bottom:1px solid #c8d6d4;white-space:nowrap;text-align:right}} th:first-child,td:first-child{{text-align:left}}thead{{background:#e9f3ef}}a{{color:#006469}}footer{{border-top:1px solid #c8d6d4;margin-top:32px}}footer p{{line-height:1.8}}
@media(max-width:600px){{main{{padding-top:21px}}table{{font-size:.89rem}}}}</style>
</head><body><main><header><p class="context">Florida NFIP building claims · November 16, 2026 payment snapshot</p>
<h1>Can better targeting narrow the payment gap?</h1><p class="lead"><strong>{result}</strong> {gapline} Claim-level RMSE {rmsetext}. {strength}</p></header>
<section><h2>Fresh 2026 comparison</h2>
<p>FEMA published {cohorts['all_loss_records']:,} Florida records with 2026 loss dates through the snapshot. The common cohort comprises {cur['n']} records with a positive building payment and a valid opening date. Observed payments totalled {money(cur['observed'])} in approximate 2025 dollars.</p>{portfolio_table(fresh)}
<p>The test required a strictly smaller absolute difference between predicted and observed dollars <em>and</em> no increase in unrounded RMSE. The selected rule raised {cur['raised']} forecasts, lowered {cur['lowered']} and left {cur['unchanged']} unchanged. Compared with the original large-claim rule, the retargeted rule's fresh absolute gap was {compare(cur['abs_gap'],prior['abs_gap'])} and its RMSE was {compare(cur['rmse'],prior['rmse'])}.</p>
<p>A separate allocation check assigned the same {money(allocation['same_total'])} to the portfolio by multiplying every original hybrid forecast by {float(allocation['scale']):.4f}. That proportional allocation had RMSE {money(allocation['proportional_rmse'])}. Targeting specific claims gave RMSE {money(allocation['retargeted_rmse'])}, {placement} at the same predicted total. The scale used predictions alone, and this diagnostic played no role in model selection.</p>
{tailtable}<p class="note"><small>The large-payment boundary of {money(freeze['threshold_2025usd'])} was fixed on training claims. These payment bands use realized outcomes solely to interpret errors.</small></p></section>
<section><h2>Where the original 2025 gate failed</h2>
<p>The earlier gate flagged 70 claims using an intake estimate that payment would exceed the training 95th percentile. Of the 21 large payments, 15 were flagged (71.43% recall). Fifteen of the 70 flagged claims exceeded the threshold (21.43% precision). Most of the 55 false positives already had a forecast above their observed payment ({fp['baseline_over']} of 55). The original rule still raised them. Only {fp['improved']} of the 55 received a more accurate forecast.</p>
<p>Multi-unit condominium associations accounted for {len(association)} false positives and {pct(sse_association/float(fp['sum_sse_change']))} of the false positives’ net increase in squared error. All six missed large claims had one insured unit and non-condominium coverage. Their estimated exceedance risks ranged from {pct(fn['probability_min'])} to {pct(fn['probability_max'])}, below the 7.91% cutoff. They accounted for {money(fn['sum_baseline_residual'])} of baseline underprediction. An intake rule can rank likely large payments while assigning extra dollars to claims whose hybrid estimate already exceeds what they will pay. {link('diagnosis/report.html','Read the original diagnosis and six-case table')} · {link('diagnosis/errors_2025.csv','Inspect all 61 original errors')}.</p></section>
<section><h2>Retrospective comparison on the 312 claims from 2025</h2>
<p>The model and weight were fixed using pre-2025 data. Their retrospective application to the original 312 claims {('passed' if pass_label(old_new)=='Yes' else 'failed')} the two requirements, with {reasons[0]} and {reasons[1]} than the hybrid. Observed payments were {money(old_new['observed'])}.</p>
{portfolio_table(old)}{cases_table}
<p>Among the 55 original false positives, the new rule lowered {fp_new['lowered']} forecasts and raised {fp_new['raised']}. Their RMSE was {compare(fp_new['rmse'],lookup(groups,2025,'FP')['baseline']['rmse'])} than the hybrid’s. Of the six missed large payments, it raised {fn_new['raised']} and lowered {fn_new['lowered']}. Their RMSE was {compare(fn_new['rmse'],lookup(groups,2025,'FN')['baseline']['rmse'])} than the hybrid’s. Overall, the new rule's 2025 RMSE was {compare(old_new['rmse'],old['old_adjusted']['rmse'])} than the original rule’s. The hybrid had the lowest RMSE of the three models in both years.</p>
<p class="note"><small>The four groups use the original rule's classifications. Raised, lowered and unchanged count the new forecast's movement relative to the hybrid. Closer means the new absolute claim error was strictly smaller than the hybrid's. Within-group movements may offset in the portfolio.</small></p></section>
<section><h2>Payment development and concentration</h2>
<p>Median follow-up from claim opening was {open_maturity['median_days']:g} days (range {open_maturity['min_days']}–{open_maturity['max_days']}). Just {rec['mature_2026']} claims had at least 180 days. The most common loss date, {rec['modal_loss_date']}, accounted for {rec['modal_count']} claims. Loss dates cluster, and FEMA event designations were unavailable for this cohort.</p>
{sensitivity}
<p>In the {followup['n']}-claim older subgroup, the retargeted rule {('met' if pass_label(followup)=='Yes' else 'missed')} the joint criterion. Its absolute gap was {compare(followup['abs_gap'],lookup(scores,2026,'>=180 days open')['baseline']['abs_gap'])} and its RMSE was {compare(followup['rmse'],lookup(scores,2026,'>=180 days open')['baseline']['rmse'])} than the hybrid’s. This subgroup has few claims and different loss dates from the recent cohort.</p>
<p class="note"><small>Positive gap reduction favors the retargeted rule. A positive RMSE change means larger per-claim error. For the primary comparison each payment was converted using 2025 annual-average CPI-U divided by CPI-U two months before the loss month. The alternative uses same-month CPI-U with October carried into November. It changes the outcome's dollar basis while retaining the frozen forecasts.</small></p>
<p>The fresh result describes positive payments recorded by the November snapshot in an incomplete loss year. Recent claims may develop additional payments, and records with zero or missing building payments were outside this conditional-severity cohort. The small older subgroup and the concentration on a single loss date limit what this comparison establishes about other periods or ultimate settlement.</p></section>
<section><h2>How the replacement was selected</h2><p>The original hybrid was retained with its weights frozen. A small boosted-tree regressor estimated observed payment minus the hybrid forecast. A separate classifier estimated the probability of a large payment. Intake features included the frozen prediction, coverage, insured units, occupancy and building characteristics, location, season and reporting delay. Candidate policies used upward adjustments for high-risk claims, upward adjustments wherever indicated, or signed adjustments for all claims. Each was tested at three shrinkage weights. Before weighting, the proposed correction was limited to a decrease of half the hybrid forecast or an increase of twice the forecast.</p>
<p>The residual and risk models used {freeze['cohorts']['train']['analytic_rows']:,} eligible 2000–2018 training cases. The hybrid had already been fitted on a subset of these historical claims, so some training residuals came from in-sample baseline forecasts. Selection used {freeze['cohorts']['validation']['analytic_rows']:,} temporally separate 2019–2020 claims. {selection} The chosen rule used {winner} at {selected_weight} of the proposed correction. On validation it {membership}, with absolute portfolio gap moving from {money(val_base['abs_gap'])} to {money(val_chosen['abs_gap'])} and RMSE from {money(val_base['rmse'])} to {money(val_chosen['rmse'])}. {correction_detail}</p>
<p>A separate analyst diagnosed the 2025 mistakes. The fitting process used only the earlier training and validation records. All baseline, prior-rule and retargeted forecasts were frozen before the fresh 2026 payments were joined for evaluation. The policy and building fields come from the retrospective public extract, which provides no original carrier intake snapshots.</p></section>
<footer><h2>Data and verification</h2><p>{files}</p></footer></main></body></html>"""
    out=HERE/'report.html'
    tmp=out.with_suffix('.partial')
    tmp.write_text(html,encoding='utf-8')
    tmp.replace(out)


if __name__=='__main__':
    main()
