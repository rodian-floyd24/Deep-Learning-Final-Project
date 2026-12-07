"""Render the claim-gate experiment from verified scores and archived evidence."""
import csv
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EV=ROOT/'evaluation'
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
def lookup(p):return {(r['scope'],r['arm']):r for r in rows(p)}
def money(x):return ('−' if float(x)<0 else '')+f'${abs(float(x)):,.2f}'
def delta(x):return ('+' if float(x)>0 else '')+money(x)
def mil(x):return ('−' if float(x)<0 else '')+f'${abs(float(x))/1e6:,.2f}M'
def count(x):return f'{int(x):,}'
def tab(headers,data):
    th=''.join('<th scope="col">'+escape(h)+'</th>' for h in headers)
    body=[]
    for row in data:
        body.append('<tr>'+''.join(('<th scope="row">'+escape(str(x))+'</th>') if i==0 else ('<td>'+escape(str(x))+'</td>') for i,x in enumerate(row))+'</tr>')
    return '<div class="table"><table><thead><tr>'+th+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
def links(pairs):return ' · '.join(f'<a href="{escape(url)}">{escape(label)}</a>' for label,url in pairs)
def main():
    audit=read(EV/'audit.json')
    assert audit['status'].upper()=='PASS'
    sc=lookup(EV/'scores.csv'); sens=lookup(EV/'wording_scores.csv')
    pack=read(ROOT/'source/receipt.json')
    names=[x['name'] for x in pack['by_storm'].values() if x['status']=='eligible']
    arms={'baseline':'No-rain hybrid','six_foot':'All forecasts ≥6 ft','height_gate':'All forecasts ≥9 ft','claim_gate':'Intake-feature gate'}
    base=sc['All storms','baseline']; primary=sc['All storms','claim_gate']; alt=sens['All storms','claim_gate']
    gapfrac=float(primary['gap_reduction'])/float(base['absolute_gap'])
    history=rows(ROOT/'rule/diagnosis.csv')
    old=tab(['Storm','Claims raised','Mean observed','Mean hybrid','Initial signed gap','Claims with lower error','RMSE change on raised claims'],[
        [r['storm'],count(r['claims']),money(r['mean_observed']),money(r['mean_baseline']),mil(r['original_gap']),count(r['n_helped']),delta(r['rmse_change'])] for r in history if r['scope']=='Triggered'])
    def model_table(scores):
        return tab(['Forecast','Raised','Predicted','Signed gap','Absolute gap closed','Claim RMSE','Storm RMSE','Joint pass'],[
            [name,count(r['raised']),mil(r['predicted']),mil(r['gap']),mil(r['gap_reduction']),money(r['claim_rmse']),money(r['storm_rmse']),
             'Reference' if a=='baseline' else 'Yes' if r['joint_pass']=='True' else 'No'] for a,name in arms.items() for r in [scores['All storms',a]]])
    storm_rows=[]
    for name in sorted(names,key=lambda n:-int(sc[n,'baseline']['n'])):
        r=sc[name,'claim_gate']; ref=sc[name,'baseline']; sr=sc[name,'six_foot']
        storm_rows.append([name, count(r['n']),count(sr['raised']),count(r['raised']),mil(ref['gap']),mil(r['gap_reduction']),delta(r['delta_claim_rmse']),
            'Yes' if r['joint_pass']=='True' else 'No'])
    storms=tab(['Storm','Claims','Six-foot eligible','Selected','Original signed gap','Absolute gap closed','RMSE change','Joint pass'],storm_rows)
    controls=next(q for q in rows(EV/'equal_dollars.csv') if q['scope']=='All storms')
    loo=sc['Without Harvey','claim_gate'];zeta=sc['Without Zeta','claim_gate']
    dev=lookup(ROOT/'claim_rule/development_scores.csv')['All development storms','claim_gate']
    orig=sc['All storms','six_foot']
    compare_claim=float(primary['claim_rmse'])-float(orig['claim_rmse'])
    compare_storm=float(primary['storm_rmse'])-float(orig['storm_rmse'])
    css="""*{box-sizing:border-box}html{color-scheme:light}body{background:#faf9f5;color:#233832;margin:0;font:16px/1.58 system-ui,sans-serif}header,main{max-width:1130px;margin:auto;padding:22px 32px}header{border-bottom:3px solid #286256}header p{font-weight:650;color:#286256}h1,h2{font-family:Georgia,serif;line-height:1.16;color:#173f33}h1{font-size:clamp(2rem,5vw,3.2rem);max-width:900px;margin:.4em 0}h2{font-size:1.7rem;margin:1.15em 0 .38em}p{max-width:96ch}.table{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #becbc3;text-align:right}th:first-child{text-align:left}thead{background:#dfece4}tbody tr:nth-child(even){background:#eff3ed}a{color:#195f4f}.lead{font-size:1.18rem}@media(max-width:580px){header,main{padding:15px}}"""
    parts=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Targeting a frozen storm-surge adjustment</title><style>'+css+'</style></head><body><header><p>Florida NFIP model · External event evaluation</p><h1>When should a surge forecast raise a claim estimate?</h1></header><main>']
    parts+=[f"""<p class="lead"><strong>The intake features improved targeting, but the rule failed the joint test.</strong> On {count(primary['n'])} claims from seven previously unused storms, raising {count(primary['raised'])} forecasts closed {mil(primary['gap_reduction'])} ({gapfrac:.2%}) of the hybrid’s shortfall. Claim-weighted RMSE fell by {money(-float(primary['delta_claim_rmse']))}. Storm-weighted RMSE rose by {money(primary['delta_storm_rmse'])}. Retain the no-rain hybrid as the default.</p>
    <h2>Why the earlier rule helped Ida and hurt Beryl and Ophelia</h2>
    <p>A fixed increase helps a claim when the observed payment is closer to the raised forecast. With a 13.77% increase, the midpoint between the original and raised forecasts is 106.89% of the original. Above that midpoint the increase reduces squared error. The following figures include only claims the original six-foot rule raised. A positive signed gap means that observed dollars exceeded predicted dollars.</p>""",old,
    """<p>The original model severely underpredicted Ida’s triggered payments, while it already overpredicted the other two groups. In Ida, the increase reduced RMSE by $4,158 among 4,398 claims in the six-to-under-nine-foot band, and by only $48 among the 4,858 at nine feet or higher. The original rule hurt 3,309 of those 4,858 higher-forecast claims. The same broad flood zones or residential occupancy also had opposite average residuals in Ida and Beryl. Four raised Ophelia claims provide limited evidence about that event. These contrasts describe forecast calibration. They cannot establish property-level flood depth or a causal storm effect.</p>
    <h2>Frozen alternatives</h2><p>The primary intake rule can raise a forecast only when the county’s forecast upper bound reaches six feet. It uses that upper bound, the original hybrid forecast, nominal building coverage and the building-elevation indicator. A ridge regression fitted on previously available storms predicts whether the payment will exceed the midpoint that makes an increase worthwhile. The fit weights each row by squared baseline forecast divided by the storm’s claim count, so the regression targets dollar squared error with each event equally weighted. Positive predicted advantage applies the original factor of 1.1377036499805193 in full. A missing or lower surge forecast leaves the prediction unchanged.</p>
    <p>The weather-only comparison raises claims at a prespecified nine-foot upper bound. We also retained the original six-foot rule and the unadjusted hybrid. The Florida-trained baseline and size of the increase were frozen for every arm. Storm name is used only to construct cohorts and evaluate error.</p>""",
    f"""<p>Historical development contained 145,498 claims from 21 storms through 2024. In leave-one-development-storm-out evaluation, the learned gate reduced pooled claim RMSE by {money(-float(dev['delta_claim_rmse']))} and equal-storm RMSE by {money(-float(dev['delta_storm_rmse']))}. The following test uses different storms, and preserves cases without numeric range matches. No 2025 losses entered development or scoring.</p>
    <h2>Results on seven additional storms</h2><p>Observed positive building payments totaled {mil(base['observed'])} in 2025 dollars. A pass requires a strictly smaller absolute dollar gap and no increase in either unrounded RMSE. Claim RMSE weights every claim equally. Storm RMSE takes the square root after averaging the seven within-storm mean squared errors equally.</p>""",model_table(sc),
    f"""<p>Compared directly with raising all six-foot cases, the claim gate changed claim RMSE by {delta(compare_claim)} and storm RMSE by {delta(compare_storm)}. To isolate targeting from the amount added, we also distributed the same {mil(controls['added'])} proportionally across all {count(controls['eligible'])} qualifying claims. Relative to that diagnostic the claim gate changed claim RMSE by {delta(controls['delta_claim_rmse'])} and storm RMSE by {delta(controls['delta_storm_rmse'])}. This equal-dollar calculation uses the assembled portfolio.</p>
    <h2>Which storms drove the result?</h2>""",storms,
    f"""<p>Harvey accounts for {int(sc['Harvey','baseline']['n'])/int(base['n']):.1%} of all claims and {mil(sc['Harvey','claim_gate']['gap_reduction'])} of the portfolio’s improvement. Excluding Harvey, claim RMSE changed by {delta(loo['delta_claim_rmse'])} and storm RMSE by {delta(loo['delta_storm_rmse'])}. Removing Zeta changed the storm-weighted result to {delta(zeta['delta_storm_rmse'])}. These overlapping comparisons illustrate sensitivity to the storm mix. Although Delta’s dollar gap shrank, its RMSE rose. Barry and Zeta were already overpredicted in aggregate. Withholding the increase preserved Alberto’s forecast.</p>
    <h2>What changes with more complete Florence forecasts?</h2>
    <p>The original bulletin parser required specific high-tide wording. Inspection of contemporaneous NHC and WMO archives identified nine additional prospective above-ground ranges in Florence advisories 58 and 62. These were available at intake. Allowing their wording raises six-foot eligibility from {count(orig['raised'])} to {count(sens['All storms','six_foot']['raised'])}. The alternative vectors were committed before any analytical payment join or scoring. Raw target page retrieval for the primary comparison had already begun when the companion vectors were committed.</p>""",model_table(sens),
    f"""<p>The alternative claim gate raised {count(alt['raised'])} claims, changed claim RMSE by {delta(alt['delta_claim_rmse'])}, and changed storm RMSE by {delta(alt['delta_storm_rmse'])}. The same decision follows under either reading of those advisories.</p>
    <h2>Limits of the test</h2>
    <p>Each event was held out of model fitting and previous surge evaluations. These are retrospective landfall-state portfolios for 2017–2024, not losses occurring after Beryl. A separate nationwide metadata check for the period immediately after Beryl through the latest mature opening found the previously unassessed label “Tropical Cyclone Eight,” which falls outside the study’s explicitly named tropical-storm or hurricane definition. New loss records from 2025 could not meet the 24-month maturity requirement at the November 16, 2026 snapshot. All included claims have valid openings and at least 24 calendar months of follow-up, which does not guarantee final settlement.</p>
    <p>Pre-intake eligibility used the earlier of opening-day midnight UTC and the midnight following loss. Forecasts must have been issued within the preceding 24 hours and pass the one-hour availability buffer. The resolved county maximum describes part of a coastal segment. It can overstate exposure at a particular property. Public building fields come from a retrospective extract. All external counties use the original hybrid’s Florida-trained geographic fallback. A few small storms, especially Zeta, have the same total influence as Harvey in storm-weighted RMSE.</p>
    <h2>Reproducible evidence</h2><p>""",
    links([('Study protocol','protocol.json'),('Earlier claim diagnosis','rule/diagnosis.csv'),('Earlier intake subgroups','rule/intake_subgroups.csv'),('Historical claim rule','claim_rule/freeze.json'),('Nine-foot rule','rule/freeze.json'),('Development folds','claim_rule/development_scores.csv'),('Fresh cohort','source/receipt.json'),('County forecasts','weather/county_forecasts.csv'),('Primary forecast commit','evaluation/issue.json'),('Full scores and leave-one-out results','evaluation/scores.csv'),('Paired claims','evaluation/pairs.parquet'),('Equal-dollar targeting comparison','evaluation/equal_dollars.csv'),('Florence wording verification','weather/wording/receipt.json'),('Alternative forecast commit','evaluation/wording_issue.json'),('Alternative scores','evaluation/wording_scores.csv'),('Independent audit','evaluation/audit.json')]),'</p></main></body></html>']
    (ROOT/'report.html').write_text(''.join(parts))
if __name__=='__main__':main()
