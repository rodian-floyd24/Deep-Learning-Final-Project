"""Render the external surge evaluation using the audited paired results."""
from pathlib import Path
from html import escape
import csv
import json

ROOT=Path(__file__).resolve().parent
EV=ROOT/'evaluation'
def read(path):return json.loads(path.read_text())
def money(x):return ('−' if x<0 else '')+f'${abs(x):,.0f}'
def mill(x):return ('−' if x<0 else '')+f'${abs(x)/1e6:,.2f}M'
def delta(x):return ('+' if x>0 else '')+money(x)
def anchor(path,title):return f'<a href="{escape(str(path),quote=True)}">{escape(title)}</a>'
def table(headers, values):
    cells='<thead><tr>'+''.join('<th scope="col">'+escape(h)+'</th>' for h in headers)+'</tr></thead>'
    for row in values:
        cells+='<tr><th scope="row">'+escape(str(row[0]))+'</th>'+''.join('<td>'+escape(str(v))+'</td>' for v in row[1:])+'</tr>'
    return '<div class="scroll"><table>'+cells+'</table></div>'

def main():
    independent=read(EV/'audit.json')
    assert str(independent.get('status','')).upper()=='PASS'
    rows=list(csv.DictReader((EV/'scores.csv').open()))
    scores={}
    for row in rows:
        scores[row['scope'],row['model']]={k:(v if k in ('scope','model','joint_pass') else float(v)) for k,v in row.items()}
    def s(g,m='adjusted'):return scores[g,m]
    agg=s('All three storms')
    baseline=s('All three storms','baseline')
    chronology=s('Beryl and Ophelia')
    exposed=s('Triggered claims')
    def text_result(row):
        return 'met all three criteria' if row['joint_pass']=='True' else 'failed the joint criterion'
    groups=['All three storms','Ida','Ophelia','Beryl','Beryl and Ophelia']
    header='<header><p>Florida NFIP model · External storm evaluation</p><h1>Testing a frozen surge adjustment on mature payments</h1></header>'
    first=f"""<p class="lead"><strong>The 13.77% increase {text_result(agg)} across three additional storms.</strong> It closed {mill(agg['gap_closed'])}, or {agg['gap_closed']/baseline['absolute_gap']:.1%}, of the original shortfall. The no-rain hybrid predicted {mill(baseline['predicted'])} against {mill(agg['observed'])} observed. Raising forecasts for {agg['triggered']:,.0f} of {agg['claims']:,.0f} claims produced {mill(agg['predicted'])} in predictions.</p>
    <p>Ida accounted for {s('Ida')['triggered']/agg['triggered']:.1%} of the increases. In Beryl and Ophelia, the hybrid already overpredicted and raising predictions increased each storm’s RMSE. The evidence favors keeping the no-rain hybrid as the default. These three landfall-state portfolios are outside Florida. They were selected for archived above-ground surge forecasts before payment amounts were requested. They measure how well the Florida-trained model and the frozen trigger transfer to other states.</p>"""
    def direction(r):return 'Under' if r['signed_gap']>0 else 'Over' if r['signed_gap']<0 else 'Exact'
    t1=table(['Portfolio','Claims','Raised','Observed','Hybrid prediction','Surge prediction','Hybrid gap','Surge gap','Joint pass'],[
        [g,f"{s(g)['claims']:,.0f}",f"{s(g)['triggered']:,.0f}",mill(s(g)['observed']),mill(s(g,'baseline')['predicted']),mill(s(g)['predicted']),
         direction(s(g,'baseline'))+' '+mill(s(g,'baseline')['absolute_gap']),direction(s(g))+' '+mill(s(g)['absolute_gap']), 'Yes' if s(g)['joint_pass']=='True' else 'No'] for g in groups])
    t2=table(['Portfolio','Claim RMSE, hybrid','Claim RMSE, surge','Change','Storm RMSE, hybrid','Storm RMSE, surge','Change'],[
        [g,money(s(g,'baseline')['claim_rmse']),money(s(g)['claim_rmse']),delta(s(g)['delta_claim_rmse']),money(s(g,'baseline')['storm_rmse']),money(s(g)['storm_rmse']),delta(s(g)['delta_storm_rmse'])] for g in groups])
    nr=s('Ida')['claims']/agg['claims']
    insight=f"""<p>Ida supplied {nr:.1%} of claims. The portfolio gap also allows one storm’s overprediction to offset another storm’s shortfall. Ida alone recovered {mill(s('Ida')['gap_closed'])}. The extra {mill(-chronology['gap_closed'])} allocated to Beryl and Ophelia further reduced the combined net shortfall even as their own overpredictions grew. Storm-weighted RMSE averages each storm’s mean squared error equally before taking the square root. A per-storm pass requires both a smaller absolute dollar gap and no increase in its RMSE.</p>
    <p>Ida’s 2021 loss dates precede August 11, 2023, the latest opening among the frozen hybrid’s old validation claims. The Florida data used to fit and select the original hybrid contained no claims from this cohort. Ophelia and Beryl both occurred after that date. Together they {text_result(chronology)}, with claim RMSE changing by {delta(chronology['delta_claim_rmse'])} and storm RMSE by {delta(chronology['delta_storm_rmse'])}.</p>
    <p>Among just the {int(exposed['claims']):,} claims that triggered, pooled claim RMSE changed by {delta(exposed['delta_claim_rmse'])} and equal-storm RMSE by {delta(exposed['delta_storm_rmse'])}. That diagnostic gives Ophelia’s four triggered claims the same total weight as Ida’s 9,256. The primary comparison above keeps every eligible claim in each portfolio.</p>"""
    time=read(ROOT/'source/receipt.json')
    date_rows=[]
    import pandas as pd
    info=pd.read_parquet(EV/'issued.parquet')
    for storm,name,state in [('AL092021','Ida 2021','Louisiana'),('AL162023','Ophelia 2023','North Carolina'),('AL022024','Beryl 2024','Texas')]:
        z=info[info.storm.eq(storm)]
        assert len(z)
        date_rows.append([name,state,time['by_storm'][storm]['explicit_storm'],time['by_storm'][storm]['insufficient_followup'],
                          f'{int(z.maturity_days.min()):,}–{int(z.maturity_days.max()):,}',f'{z.surge_ft.notna().sum():,}',f'{z.triggered.mean():.1%}'])
    t3=table(['Storm','Landfall state','Explicit positive claims','Below 24 months','Days since opening','Numeric county match','Raised'],date_rows)
    sources=' · '.join(anchor(p,t) for p,t in [('https://www.nhc.noaa.gov/archive/2021/al09/al092021.public.015.shtml','Ida advisory 15'),('https://www.nhc.noaa.gov/archive/2023/al16/al162023.public.006.shtml','Ophelia advisory 6'),('https://www.nhc.noaa.gov/archive/2024/al02/al022024.public.037.shtml','Beryl advisory 37'),('https://www.nhc.noaa.gov/news/pns8_2009.shtml','NHC change in height reference')])
    record=' · '.join(anchor(p,t) for p,t in [('design.json','Study design'),('cohort/florida_storm_inventory.csv','Florida storm inventory'),('source/receipt.json','Claim selection'),('weather/published/active_forecasts.csv','Bulletin timestamps'),('geography/matches.csv','Coastal matches'),('geography/water_receipt.json','Waterbody sources'),('evaluation/county_forecasts.csv','County and intake lookups'),('hybrid/replay.json','Baseline replay'),('evaluation/issue.json','Frozen forecasts'),('evaluation/scores.csv','Unrounded scores'),('evaluation/trigger_groups.csv','Triggered and untriggered claims'),('evaluation/pairs.parquet','Paired predictions and outcomes'),('evaluation/audit.json','Independent verification')])
    method=f"""<h2>Which storms qualified?</h2><p>Of 34 named Florida storms identified in the 2000–2024 project data, 13 had already entered hybrid training or selection, six had entered surge development, and twelve had previously been tested. The three unused storms, Gordon (2000), Allison (2001), and Barry (2001), used a surge height reference based on normal tide. Applying the six-foot above-ground threshold to those values would change its meaning. The later Florida Isaias sample had only 24–40 days of development. No 2025 losses were used.</p>
    <p>The three external cohorts keep every explicitly named positive building-payment claim from the relevant state and storm with valid chronology and at least 24 calendar months since opening at the November 16, 2026 snapshot. Elapsed development measures payment maturity. The public extract has no indicator verifying ultimate settlement. All amounts are in the project’s 2025 dollars.</p>{t3}
    <h2>What the model could know at intake</h2><p>The cutoff was midnight UTC on the earlier of the opening day or the day after loss. The latest available public bulletin from each active Atlantic cyclone had to be less than 24 hours old and clear a one-hour publication buffer. Numerical above-ground ranges were checked against the WMO and NHC archives. A county received the highest forecast upper bound for a matched coastal segment or directly adjoining named water body. A boundary match is a county-level signal and may cover only part of its shoreline. Carrier receipt times and insured parcels’ water depths are unavailable.</p>
    <p>The lookup uses only county and cutoff. The model keeps its trained Florida county fallback for all external counties. All 24 Ida claims with missing geography remain at baseline. Neither these adaptations to new geographic names nor the two-year maturity rule used payment amounts. The original model and exact multiplier were frozen. A replay of 2,473 earlier Florida claims reproduced the original hybrid predictions.</p>
    <p>{sources}</p><h2>Data and verification</h2><p>{record}</p>"""
    css='*{box-sizing:border-box}body{margin:0;background:#fcfbf8;color:#203932;font:17px/1.5 system-ui,sans-serif}header,main{max-width:1160px;margin:auto;padding:22px 34px}header{border-bottom:3px solid #326959}header p{color:#326959;font-weight:650;margin-bottom:6px}h1,h2{font-family:Georgia,serif;line-height:1.14;color:#173c30}h1{font-size:clamp(2rem,5vw,3rem);max-width:900px;margin:0 0 15px}h2{font-size:1.6rem;margin-top:30px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:8px 7px;border-bottom:1px solid #d0ddd4;text-align:right}th:first-child{text-align:left}thead{background:#deeae2}tr:nth-child(even){background:#f0f4ee}a{color:#146955}.lead{font-size:1.15rem}@media(max-width:640px){header,main{padding:15px}}'
    html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>External validation of the storm-surge adjustment</title><style>'+css+'</style></head><body>'+header+'<main>'+first+'<h2>Portfolio dollars</h2>'+t1+'<h2>Claim- and storm-weighted error</h2>'+t2+insight+method+'</main></body></html>'
    (ROOT/'report.html').write_text(html)
if __name__=='__main__':main()
