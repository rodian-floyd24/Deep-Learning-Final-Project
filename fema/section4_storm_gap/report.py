"""Render the dollar-gap investigation from independently verified comparisons."""
from html import escape
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
E=ROOT/'evaluation'
D=ROOT/'diagnosis'
F=ROOT/'fresh'
NAMES={'baseline':'No-rain hybrid','selected':'Validation-selected adjustment','scalar':'Constant multiplier','full':'Full targeted adjustment'}
def jsonfile(p): return json.loads(p.read_text())
def num(a): return f'{a:,}'
def money(a): return f'${a:,.2f}'
def bn(a): return f'${a/1e9:,.3f}B'
def mm(a): return f'${a/1e6:,.2f}M'
def signed(a,fmt): return ('−' if a<0 else '')+fmt(abs(a))
def table(cols,rows):
    head=''.join('<th scope="col">'+escape(c)+'</th>' for c in cols)
    body=''.join('<tr>'+''.join(('<th scope="row">'+escape(str(v))+'</th>') if k==0 else ('<td>'+escape(str(v))+'</td>') for k,v in enumerate(row))+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def heading(title): return '<h2>'+escape(title)+'</h2>'
def p(content): return '<p>'+content+'</p>'
def links(items): return '<p class="links">'+' · '.join(f'<a href="{escape(path,quote=True)}">{escape(name)}</a>' for name,path in items)+'</p>'
def block(title,contents): return heading(title)+''.join(contents)

def main():
    source=jsonfile(D/'receipt.json')
    totals=source['totals'];q=source['training_quantiles']
    model=jsonfile(ROOT/'model/freeze.json')
    for path in (F/'score_receipt.json',E/'later_audit.json',E/'independent.json',ROOT/'model/verification.json'):
        assert jsonfile(path)['status']=='PASS'
    storms=pd.read_csv(D/'by_storm.csv')
    payments=pd.read_csv(D/'payment_bands.csv')
    scores=pd.read_csv(E/'summary.csv').set_index(['period','arm'])
    fresh=pd.read_csv(F/'summary_2026.csv').set_index('model')
    info=jsonfile(F/'feature_receipt.json')['cohort']
    test=scores.loc['2021-2024']; validation=scores.loc['2020 validation']
    by=pd.read_csv(E/'by_storm.csv'); leave=pd.read_csv(E/'leave_one_out.csv')
    tests=['baseline','selected','full','scalar']
    assert test.loc[['full','scalar'],'passes_all_three'].all() and model['selected_weight']==0.
    assert not fresh.pass_all.any()
    largest=pd.read_csv(D/'largest_errors.csv').query("direction=='underforecast'").sort_values('shortfall_rank')
    exposure=pd.read_csv(D/'intake_exposure.csv').set_index(['dimension','group'])
    one=exposure.loc[('insured_unit_band','one insured unit')]
    multi=exposure.loc[('insured_unit_band','multiple insured units')]
    text=['<header><p class="course">Florida NFIP · Conditional building-payment severity</p><h1>Where did the flood payment forecasts fall short?</h1><p class="subtitle">A claim-level reconciliation and a test of two adjustments available at intake.</p></header><main>']
    text.append(p(f'<strong>Helene and Ian account for {storms.head(2).net_share.sum():.2%} of the {bn(totals["net_gap"])} shortfall.</strong> Both adjustments narrowed the historical gap and lowered both RMSEs across twelve storms. On the two validation storms and on the later Isaias claims, they increased an existing overforecast. The validation rule retained the original hybrid.'))
    text.append(block('Which storms and claims explain the gap',[
        p(f"Across {totals['claims']:,} matched positive-payment claims, the hybrid predicted {bn(totals['baseline'])} of {bn(totals['observed'])} observed. The {totals['under_count']:,} underforecasts added {bn(totals['under_dollars'])} of shortfall. The {totals['over_count']:,} overforecasts offset {bn(totals['over_dollars'])}. Each storm and each claim contributes once to the net."),
        '<figure><a href="gap_contributions.png"><img src="gap_contributions.png" alt="Two decompositions of the net shortfall. Helene and Ian dominate the storm totals. The largest payment band contribution is from the training 90th to 99th percentile."></a></figure>',
        table(['Storm','Scored claims','Observed','Forecast','Net shortfall','Share of net'],[[r.storm_name+' '+str(r.loss_year),num(r.claims),mm(r.observed),mm(r.baseline),signed(r.net_gap,mm),f'{r.net_share:.2%}'] for r in storms.itertuples()]),
        p('The two panels are alternative partitions of the same money. The payment bands below use boundaries calculated from the 21,362 matched training claims. The eventual payment and the error rank are available only when interpreting the forecasts.'),
        table(['Observed payment in 2025 dollars','Claims','Net shortfall','Share of net','Share of squared error'],[[label,num(r.claims),signed(r.net_gap,bn),f'{r.net_share:.2%}',f'{r.squared_error_share:.2%}'] for label,r in zip([f"Below {money(q['P50'])}",f"{money(q['P50'])} to <{money(q['P90'])}",f"{money(q['P90'])} to <{money(q['P99'])}",f"{money(q['P99'])} to <{money(q['P99.9'])}",f"{money(q['P99.9'])} and above"],payments.itertuples())]),
        p(f"Within the historical 90th–99th percentile band, Helene contributed $1.829B and Ian $1.360B. At the other extreme, two Ian condominium-association records, covering {int(largest.iloc[0].policyCount)} and {int(largest.iloc[1].policyCount)} units, each missed by more than $11M."),
        p(f"Recorded coverage also distinguishes the two objectives. The {int(one.claims):,} one-unit records contributed {bn(one.net_gap)} of the shortfall ({one.net_share:.2%}). The {int(multi.claims):,} multi-unit records contributed {bn(multi.net_gap)} and {multi.squared_error_share:.2%} of pooled squared error. Broad underprediction among one-unit claims moves the portfolio total, while errors on a relatively small set of multi-unit records have substantial influence on RMSE."),
        links([('Every scored claim','diagnosis/claim_decomposition.parquet'),('Largest individual errors','diagnosis/largest_errors.csv'),('Storm and payment band','diagnosis/storm_payment_bands.csv'),('Policy and coverage groups','diagnosis/intake_exposure.csv')])]))
    text.append(block('The intake adjustment test',[
        p('The new rule crosses the frozen hybrid forecast’s training tertile with nominal building coverage and recorded policy count. Within each group, it estimates the ratio of observed to predicted dollars, gives the four training storms equal weight, and shrinks sparse estimates toward one. Unsupported groups retain the hybrid forecast. Eligible multipliers can raise or lower a forecast. All seven groups with training support learned increases.'),
        p('On Sally and Eta, the rule tested five adjustment strengths from zero to full. A candidate had to preserve both RMSEs before it could be selected on absolute dollar gap. Validation selected zero. The full adjustment was committed as a challenger regardless of that choice. The constant multiplier of 1.27889 was already fitted on the earlier training storms by minimizing storm-weighted squared error. Neither rule used storm names, observed payments or eventual error classifications as intake predictors.'),
        table(['2021–2024 · 12 storms','Predicted','Net shortfall','Gap closed','Claim RMSE','Storm RMSE'],
              [[NAMES[k],bn(test.loc[k,'predicted']),bn(test.loc[k,'signed_gap']),f"{test.loc[k,'pct_gap_closed']:.2f}%",money(test.loc[k,'claim_rmse']),money(test.loc[k,'storm_rmse'])] for k in tests]),
        p('The full adjustment produced the lowest claim-weighted RMSE. The constant multiplier closed more of the total gap and produced the lowest storm-weighted RMSE. On this portfolio, both met the strict requirement of reducing absolute dollar error without increasing either unrounded RMSE.'),
        p('Claim-weighted RMSE is the square root of the average squared error across individual claims. Storm-weighted RMSE first calculates one mean squared error per storm, gives every storm equal weight, and then takes the square root. Payments and forecasts are in 2025 dollars.'),
        links([('Validation grid','model/validation_selection.csv'),('Learned multipliers','model/training_cells.csv'),('Frozen forecasts','model/test_forecast_receipt.json'),('Historical comparisons','evaluation/summary.csv')])]))
    subsets=['2020 validation','2021-2023','2024','After comparator validation openings']
    rows=[]
    for group in subsets:
        for a in ['full','scalar']:
            r=scores.loc[(group,a)]
            rows.append([group,NAMES[a],num(r.n),r.storms,signed(r.gap_reduction,mm),signed(r.delta_claim_rmse,money),signed(r.delta_storm_rmse,money),'Yes' if r.passes_all_three else 'No'])
    om=leave[leave.omitted=='Ian'].set_index('arm')
    text.append(block('How much the conclusion depends on the loss period',[
        p(f"Both adjustments passed individually for the same six storms: Debby (2024), Francine, Helene, Ian, Idalia and Milton. Removing Ian still left a smaller dollar gap and lower claim RMSE, but equal-storm RMSE increased by {money(om.loc['full','delta_storm_rmse'])} for the full adjustment and {money(om.loc['scalar','delta_storm_rmse'])} for the constant. Each passed in the other eleven leave-one-storm-out comparisons."),
        p('A positive dollar-gap reduction is favorable. A negative RMSE change is favorable. A pass requires all three conditions in the same row.'),
        table(['Period','Adjustment','Claims','Storms','Gap reduction','Claim RMSE change','Storm RMSE change','Pass'],rows),
        p('Training used four separate storm cohorts with claims opened before 2019. Selection used 5,980 claims from Sally and Eta opened before 2021. The 2021–2024 cohort had been reviewed in the earlier weather study. The constant was frozen before its original assessment. The analyst fitting the new targeted rule used development outcomes only. The original hybrid had used some older-loss validation claims opened through August 11, 2023. The final two rows above restrict the test to storms beginning after that date.'),
        links([('All storms','evaluation/by_storm.csv'),('All single-storm omissions','evaluation/leave_one_out.csv'),('Original hybrid chronology','../section4_storm_modalities/claims/baseline_chronology.json')])]))
    txt=(
        f"2025 stayed out of fitting, threshold selection and calibration. An outcome-free inventory covered all 722 Florida loss records in 2025. It found 687 without a FEMA event label and 35 labeled as a nor’easter; none identified a named tropical cyclone. The next eligible event was Hurricane Isaias in October 2026. The later check used all {info['n_claims']} intake-valid, positive-payment Isaias claims across {info['counties']} counties. The tabular models required no weather match."
    ).replace('nor’easter; none','nor’easter. None')
    text.append(block('Later check on Hurricane Isaias',[
        p(txt),
        table(['Isaias · one storm','Observed','Predicted','Overforecast','RMSE, either weighting'],
            [[NAMES[k],mm(fresh.loc[k,'observed']),mm(fresh.loc[k,'predicted']),mm(-fresh.loc[k,'obs_minus_pred']),money(fresh.loc[k,'claim_rmse'])] for k in tests]),
        p(f"Here the hybrid already overforecast by {mm(fresh.loc['baseline','absolute_gap'])}. The full adjustment increased the overforecast by {mm(fresh.loc['full','delta_absolute_gap'])} and RMSE by {money(fresh.loc['full','delta_claim_rmse'])}. Both weightings coincide for a single storm. Isaias had only {info['opening_followup_min']}–{info['opening_followup_max']} days of payment follow-up at the November 16, 2026 snapshot, with a median of {int(info['opening_followup_median'])} days. Later payments could change both membership and severity. This event also formed part of a broader 2026 portfolio examined in prior work."),
        p('The later comparison uses approximate 2025 dollars with a previously published two-month-lag CPI-U conversion. All four forecasts were committed by claim ID before joining observed payments for this evaluation. Public policy descriptors approximate what a carrier could use at intake. The public data do not preserve carrier intake snapshots.'),
        links([('2025 and 2026 event inventory','fresh/event_inventory.json'),('National Hurricane Center advisory','https://www.nhc.noaa.gov/archive/2026/al09/al092026.public.013.shtml'),('Later score table','fresh/summary_2026.csv'),('Paired Isaias records','fresh/paired_2026.parquet'),('Forecast issuance','fresh/issue_receipt.json')])]))
    text.append(block('Verification and reproducibility',[p('Independent reconstructions checked the claim membership, original payments, intake multipliers, signed gaps, both RMSE calculations and storm-level results. The linked code and receipts identify the exact features, fitted models and scored forecasts.'),
        links([('Diagnosis and source hashes','diagnosis/receipt.json'),('Diagnostic code','diagnosis/decompose.py'),('Model design','model/design.json'),('Fit and apply','model/adjust.py'),('Model verification','model/verification.json'),('Historical scoring code','evaluation/score.py'),('Historical paired forecasts','evaluation/paired_test.parquet'),('Historical numerical audit','evaluation/independent.json'),('Independent Isaias audit','evaluation/later_audit.json')])]))
    css="""*{box-sizing:border-box}body{background:#fcfbf7;color:#20312d;font:17px/1.55 -apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0}header,main{max-width:1060px;margin:auto;padding:28px 38px}header{padding-top:44px;border-bottom:3px solid #296756}.course{color:#357362;font-weight:650;margin:0 0 10px}h1,h2{font-family:Georgia,serif;color:#163b30;line-height:1.13}h1{font-size:clamp(32px,5vw,53px);max-width:790px;margin:0}h2{font-size:28px;margin:35px 0 10px}.subtitle{font-size:20px;margin-bottom:0}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:7px 8px;border-bottom:1px solid #ccd6d1;text-align:right}th:first-child{text-align:left}thead{background:#e2ece5}tbody tr:nth-child(even){background:#f1f4ef}figure{margin:22px 0}img{display:block;max-width:100%;height:auto}a{color:#166755;text-underline-offset:2px}.links{font-size:15px}@media(max-width:680px){header,main{padding:20px 15px}table{font-size:13px}}@media print{body{background:white;font-size:11pt}header,main{padding:8px;max-width:none}h2{break-after:avoid}figure,tr{break-inside:avoid}}"""
    html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Florida NFIP payment gap</title><style>'+css+'</style></head><body>'+''.join(text)+'</main></body></html>'
    (ROOT/'report.html').write_text(html)

if __name__=='__main__':main()
