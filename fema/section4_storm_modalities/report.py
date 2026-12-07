"""Render the study report from the committed results and independent checks."""
from html import escape
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'comparison'
RUN=ROOT/'models/run_01'
NAMES={'baseline':'No-rain hybrid','text':'Hybrid + text','radar':'Hybrid + radar','both':'Hybrid + text and radar',
       'scalar':'Hybrid × training scalar','text_step12':'Text at step 12','radar_step12':'Radar at step 12','both_step12':'Both at step 12'}
PRIMARY=['baseline','text','radar','both']
SECONDARY=['scalar','text_step12','radar_step12','both_step12']
def read(p): return json.loads(p.read_text())
def cash(x): return f'${x:,.2f}'
def delta(x): return ('−' if x<0 else '+' if x>0 else '')+cash(abs(x))
def link(path,label): return '<a href="'+escape(str(path),quote=True)+'">'+escape(label)+'</a>'
def table(cols, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th scope="col">'+escape(s)+'</th>' for s in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">'+v+'</th>') if i==0 else ('<td>'+v+'</td>') for i,v in enumerate(r))+'</tr>' for r in rows)+'</tbody></table></div>'
def p(s): return '<p>'+s+'</p>'
def h(s): return '<h2>'+s+'</h2>'

def run():
    summary=pd.read_csv(OUT/'summary.csv').set_index('model')
    each=pd.read_csv(OUT/'by_storm.csv')
    leave=pd.read_csv(OUT/'leave_one_storm_out.csv')
    later=pd.read_csv(OUT/'later_storms.csv').set_index('model')
    val=pd.read_csv(RUN/'validation_metrics.csv').set_index('model')
    cov=pd.read_csv(ROOT/'inputs/coverage.csv')
    excluded=pd.read_csv(ROOT/'inputs/eligibility.csv')
    rec=read(ROOT/'inputs/receipt.json')
    freeze=read(RUN/'model_freeze.json')
    score=read(OUT/'score_receipt.json')
    audit=read(ROOT/'claims/independent_audit.json')
    assert score['status']==audit['status']=='PASS'
    weather_audit=read(ROOT/'weather/audit.json')
    assert weather_audit['status']=='PASS'
    steps=freeze['selected_steps']
    paired=pd.read_parquet(OUT/'paired_test.parquet',columns=['id','context_id','observed','baseline','text_step12'])
    counts=each[each.model.eq('baseline')].sort_values('n_claims',ascending=False)
    ns=len(counts); n=counts.n_claims.sum()
    parts=['<header><p class="course">NFIP building claims · Florida</p><h1>Can forecast text and radar improve flood payment predictions?</h1><p class="subtitle">A held-out comparison across named tropical cyclones, with all errors in 2025 dollars.</p></header><main>']
    primary=summary.loc[PRIMARY]
    bothbetter=[NAMES[k] for k in PRIMARY[1:] if primary.loc[k,'delta_claim_rmse']<0 and primary.loc[k,'delta_storm_rmse']<0]
    same=[NAMES[k] for k in PRIMARY[1:] if steps[k]==0]
    if bothbetter:
        result=' and '.join(bothbetter)+' reduced both measures of held-out error.'
    elif len(same)==3:
        result='Validation selected the unchanged no-rain hybrid for all three weather models. Their held-out predictions matched the baseline claim for claim.'
    else:
        result='None of the three validation-selected weather models reduced both measures of held-out error.'
    if len(same)>0 and len(same)<3:
        result+=' Validation returned '+', '.join(same)+' to step zero, which reproduces the baseline for every claim.'
    parts += [h('Held-out performance'),p(f'<strong>{result}</strong> All four arms scored the same {n:,} claims in {ns} storms.'),
      table(['Model','Selected step','Claim RMSE','Change','Storm RMSE','Change'],
            [[NAMES[k],str(steps.get(k,'—')),cash(r.claim_rmse),delta(r.delta_claim_rmse),cash(r.storm_rmse),delta(r.delta_storm_rmse)] for k,r in primary.iterrows()]),
      p('Claim RMSE gives each claim one vote. Storm RMSE first averages squared claim errors within each storm and then gives each storm equal weight before taking the square root. Negative changes favor the weather model.'),
      p(f'{counts.iloc[0].storm_name} and {counts.iloc[1].storm_name} together supplied {counts.head(2).n_claims.sum():,} claims ({counts.head(2).n_claims.sum()/n:.1%}). The smallest storm, {counts.iloc[-1].storm_name}, supplied {counts.iloc[-1].n_claims:,}. Each storm contributes one twelfth of the storm-weighted mean squared error.')]
    parts+=[h('Performance within each storm')]
    pivot=each.pivot(index='storm',columns='model',values='rmse')
    c=counts.set_index('storm')
    rr=[]
    for storm in sorted(c.index,key=lambda s:(s[-4:],s[2:4])):
        row=pivot.loc[storm]; sc=c.loc[storm]
        rr.append([sc.storm_name+' '+storm[-4:],f'{sc.n_claims:,}',cash(row.baseline),*[delta(row[k]-row.baseline) for k in PRIMARY[1:]]])
    parts.append(table(['Storm','Claims','Baseline RMSE','Text change','Radar change','Both change'],rr))
    ir=[]
    for key in PRIMARY[1:]:
        sub=leave[leave.model==key]
        k=each[each.model==key].delta_rmse
        ir.append([NAMES[key],f'{(k<0).sum()} / {(k==0).sum()} / {(k>0).sum()}',delta(sub.delta_claim_rmse.min())+' to '+delta(sub.delta_claim_rmse.max()),delta(sub.delta_storm_rmse.min())+' to '+delta(sub.delta_storm_rmse.max())])
    parts += [p('Removing each test storm in turn gives the following range of changes. Each omission reweights the remaining claims and storms using the original fitted models.'),table(['Model','Storms better / tied / worse','Claim RMSE change range','Storm RMSE change range'],ir)]
    parts += [h('Validation and calibration'),p('The experiment used the same four-way comparison, initial baseline and training budget throughout. Each arm selected the earliest checkpoint achieving the lowest unrounded validation storm RMSE among steps 0, 1, 2, 4, 8 and 12. Step zero applies a multiplier of exactly one.'),
              table(['Model','Validation claim RMSE','Validation storm RMSE'],[[NAMES[k],cash(val.loc[k,'claim_rmse']),cash(val.loc[k,'storm_rmse'])] for k in PRIMARY]),
              p(f'A training-only constant multiplier of {freeze["scalar"]:.5f} measures how much a statewide recalibration can achieve without weather. The fixed 12-update runs show the effect of training each branch to its planned limit. These comparisons used the same precommitted test claims and forecasts.'),
              table(['Sensitivity','Validation storm RMSE','Test claim RMSE','Change','Test storm RMSE','Change'],[[NAMES[k],cash(val.loc[k,'storm_rmse']),cash(summary.loc[k,'claim_rmse']),delta(summary.loc[k,'delta_claim_rmse']),cash(summary.loc[k,'storm_rmse']),delta(summary.loc[k,'delta_storm_rmse'])] for k in SECONDARY])]
    if len(same)==3:
        tx=summary.loc['text_step12']; sc=summary.loc['scalar']
        wins=each.loc[each.model.eq('text_step12'),'delta_rmse'].lt(0).sum()
        omitted=leave.loc[leave.model.eq('text_step12')].sort_values('delta_storm_rmse').iloc[-1]
        observed=paired.observed.sum(); base_test=paired.baseline.sum()
        mult=(paired.text_step12/paired.baseline).groupby(paired.context_id).first()
        parts += [p(f"The held-out gains are consistent with upward recalibration. The frozen hybrid predicted ${val.loc['baseline','predicted_total']/1e6:,.1f} million for validation storms Sally and Eta, which paid ${val.loc['baseline','observed_total']/1e6:,.1f} million. On the twelve later storms it predicted ${base_test/1e9:.2f} billion against ${observed/1e9:.2f} billion observed. The fully trained text model increased every held-out forecast, with a county-day multiplier ranging from {mult.min():.3f} to {mult.max():.3f}."),
                  p(f"Text at step 12 lowered claim RMSE by {cash(-tx.delta_claim_rmse)} and storm RMSE by {cash(-tx.delta_storm_rmse)} on test. A single scalar achieved most of those reductions. The text model’s additional advantage over the scalar was {cash(sc.claim_rmse-tx.claim_rmse)} in claim-weighted RMSE and {cash(sc.storm_rmse-tx.storm_rmse)} in storm-weighted RMSE. Text reduced RMSE relative to the hybrid for {wins} of {ns} storms. Leaving out {omitted.omitted_name} changed its storm-weighted result to {delta(omitted.delta_storm_rmse)} against the hybrid. Taking the arithmetic mean of the twelve individual storm RMSEs gives {cash(tx.mean_storm_rmse)} for text and {cash(summary.loc['baseline','mean_storm_rmse'])} for the hybrid. These results limit the evidence for a weather-specific improvement."),
                  '<details><summary>Fixed 12-update changes by storm</summary>'+table(['Storm','Claims','Training scalar','Text','Radar','Both'],
                   [[c.loc[storm].storm_name+' '+storm[-4:],f"{c.loc[storm].n_claims:,}",*[delta(pivot.loc[storm,k]-pivot.loc[storm,'baseline']) for k in SECONDARY]] for storm in sorted(c.index,key=lambda s:(s[-4:],s[2:4]))])+'</details>']
    parts += [h('Which claims and storms qualified'),p('The outcome is the observed positive NFIP building payment in constant 2025 dollars. An explicit FEMA claim event name and the Atlantic cyclone season identify each storm. The event identity supplies the split, weights and assessment label only. A claim must have a valid opening date, usable county and both eligible weather products. Multiple claims may share a county-day.')]
    rows=[]
    for s,name in [('train','Fit · through 2018'),('validation','Select · 2019–20'),('test','Score · 2021–24')]:
        v=rec['splits'][s]; storms=cov[cov.split.eq(s)&cov.retained.gt(0)].sort_values(['first_loss','storm_id'])
        rows.append([name,f"{v['claims']:,} / {v['candidate']:,}",f"{v['contexts']:,}",f"{v['dates']:,}",f"{v['discussions']:,}",', '.join(storms.storm_name)])
    parts += [table(['Partition','Matched / eligible claims','County-days','Weather dates','Discussions','Matched storms'],rows),
              p('Candidate counts above follow claim-level event, geography and opening-date checks. The coverage and exclusion tables preserve every candidate storm. The two 2012 storms lost their radar matches because the archived image versions carry 2016 timestamps. Monroe County spans two land forecast offices and its county-only records cannot resolve the correct forecast.'),
              p(f"Loss of coverage was uneven. For Irma, {int(excluded.loc[(excluded.storm_id=='AL112017') & (excluded.text_reason=='ambiguous_county_office'),'claims'].sum()):,} training claims fell in Monroe County. The strict byte-level duplicate check removed {int(excluded.loc[excluded.text_reason=='ambiguous_simultaneous_originals','claims'].sum()):,} more training claims from Matthew. Those archive envelopes differed only in their transport counters and carried identical forecast narratives. In the held-out years, both modalities were available for {n / rec['splits']['test']['candidate']:.2%} of eligible claims."),
              p(' · '.join([link('inputs/coverage.csv','Coverage by storm'),link('inputs/eligibility.csv','Weather exclusion counts'),link('claims/cohort_flow.csv','Claim eligibility flow'),link('claims/storm_attribution.csv','FEMA storm attribution')]))]
    parts += [h('What was knowable at intake'),p('Because the public release gives opening dates, the weather anchor is 18:00 UTC on the earlier of the loss date or the day before opening. The availability deadline is midnight UTC immediately after that anchor, no later than the start of the opening day. This deliberately omits some information that might have arrived later before a specific claim was filed.'),
              p('Text uses the most recent eligible original NWS land forecast discussion for the county’s historical forecast office within the preceding 24 hours. Both its bulletin header and printed time must place issuance by the anchor. An hour is added to the later time before checking the intake deadline. The model reads up to 256 tokens using a vocabulary built from distinct training bulletins.'),
              p('Radar uses one 18:00 UTC national base-reflectivity mosaic and its own georeferencing file. Their nominal and archived modification times must all precede the deadline by more than an hour. County-centered 128 × 128 radar crops become two 64 × 64 channels through maximum pooling of reflectivity and its return mask. Zero return can mean missing coverage or no encoded echo. The fixed county coordinates predate the storms. The archive’s upstream radar product changed in April 2022, which can affect comparability across years.'),
              p('Archive times establish a conservative public-availability proxy. Historical carrier receipt logs and the insurance policy record exactly as displayed at intake are unavailable. FEMA’s administrative snapshot was dated November 16, 2026. The prediction problem is conditional on a later observed positive payment.'),
              p(' · '.join([link('weather/contexts.csv','Weather sources and timestamps'),link('weather/receipt.json','Weather acquisition receipt'),link('weather/audit.json','Source and pixel audit'),link('https://mesonet.agron.iastate.edu/nws/text.php','NWS text archive'),link('https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/','IEM radar documentation'),link('claims/events_2024_source.json','OpenFEMA source requests'),link('claims/roster_receipt.json','Atlantic storm identifiers')]))]
    parts += [h('What the network learned from'),p('Each claim retains its original frozen Gamma GLM–neural point forecast. A weather head learns a county-day multiplier between 0.5 and 2. The text branch pools eight-dimensional word embeddings with masked attention. The radar branch uses two convolutions and global average pooling. The combined head joins both representations before predicting the multiplier. Every training storm contributes equal total weight to squared dollar error.')]
    weather=pd.read_csv(ROOT/'weather/contexts.csv')
    ex=weather[weather.matched.eq(1) & weather.split.eq('train')].copy()
    if len(ex):
        example=ex.sort_values(['encoded_fraction','context_id'],ascending=[False,True]).iloc[0]
        parts.append('<figure><img width="148" height="148" src="'+escape(example.radar_path)+'" alt="Archived county-centered radar reflectivity crop used in training"><figcaption>Training example with the highest radar return coverage. County FIPS '+str(example.county_fips)+', '+str(example.weather_day)+'. '+link(example.text_path,'Read the paired discussion')+' · '+link(example.source_path,'Original bulletin')+' · '+link(example.png_url,'National mosaic')+'</figcaption></figure>')
    l=later.loc['baseline']
    parts += [h('Chronology and scope'),p('Training, validation and assessment share no named cyclone, weather day, county-day context or original forecast discussion. The new weather heads train only on openings before 2019 and select checkpoints only on openings before 2021. Claim years through 2024 had already appeared in earlier project work. The report measures transfer to storms held out from the weather models.'),
              p('The inherited hybrid had used 106 older-loss validation claims that opened from 2021 to August 11, 2023. As a chronology check, the table below keeps only whole test storms whose first matched loss came after that last opening. Payment development dates still preclude a literal historical deployment reconstruction. The 2025 loss period is excluded throughout.'),
              table([f'Later storms ({int(l.n_storms)} storms, {int(l.n_claims):,} claims)','Claim RMSE','Change','Storm RMSE','Change'],[[NAMES[k],cash(later.loc[k,'claim_rmse']),delta(later.loc[k,'delta_claim_rmse']),cash(later.loc[k,'storm_rmse']),delta(later.loc[k,'delta_storm_rmse'])] for k in PRIMARY]),
              p('County-level geography, one radar frame, few training storms and only two validation storms limit extrapolation to future catastrophes. The number of distinct storms determines how much evidence this test provides about transfer.'),
              h('Reproduction and verification'),p('The scoring commitment binds forecast IDs, features, checkpoints, vocabulary, protocol and the expected outcome-file hash before the first analytic join to test payments. Independent arithmetic verifies the primary errors from paired forecasts and observed payments.'),
              p(' · '.join([link('protocol.json','Study protocol'),link('models/design.json','Model settings'),link('claims/baseline_chronology.json','Comparator chronology'),link('inputs/receipt.json','Input hashes'),link('models/run_01/model_freeze.json','Checkpoint freeze'),link('models/run_01/checkpoint_selection.csv','Validation checkpoints'),link('models/run_01/heldout_receipt.json','Issued forecasts'),link('comparison/pre_score_commit.json','Scoring commitment'),link('comparison/score_receipt.json','Scoring receipt'),link('claims/independent_audit.json','Independent audit')])),
              p(' · '.join([link('comparison/summary.csv','Full score table'),link('comparison/by_storm.csv','Storm-level scores'),link('comparison/leave_one_storm_out.csv','Omission sensitivity'),link('comparison/later_storms.csv','Later storms'),link('comparison/paired_test.parquet','Scored claim pairs'),link('claims/README.md','Claim preparation'),link('make_keys.py','County-day construction'),link('weather/README.txt','Weather acquisition commands'),link('pack.py','Model input preparation'),link('models/README.txt','Training and replay commands'),link('score.py','Scoring code')])),'</main>']
    css="""*{box-sizing:border-box}body{margin:0;background:#fcfbf7;color:#1e302d;font:17px/1.55 -apple-system,BlinkMacSystemFont,'Arial',sans-serif}header,main{max-width:1050px;margin:auto;padding:32px 40px}header{border-bottom:3px solid #1b6154;padding-top:48px}.course{font-weight:680;color:#326d61;margin:0 0 8px}h1,h2{font-family:Georgia,serif;line-height:1.12;color:#163c33}h1{max-width:800px;font-size:clamp(32px,5vw,54px);margin:0}h2{margin:35px 0 12px;font-size:29px}main h2:first-child{margin-top:0}.subtitle{font-size:20px;margin-bottom:0}.scroll{overflow-x:auto;margin:12px 0 17px}table{border-collapse:collapse;font-size:15px;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px 10px;border-bottom:1px solid #cdd7d0;text-align:right}th:first-child,td:first-child{text-align:left}thead th{background:#e2ece5;vertical-align:bottom}tbody tr:nth-child(even){background:#f3f5ef}a{color:#146655;text-underline-offset:2px}figure{display:flex;align-items:center;gap:18px;margin:1em 0;background:#e9efeb;padding:16px}figure img{image-rendering:pixelated;background:#23333a}figcaption{max-width:600px}@media(max-width:680px){header,main{padding:22px 15px}table{font-size:13px}figure{align-items:flex-start}figure img{width:90px;height:90px}}@media print{body{background:white;font-size:11pt}header,main{max-width:none;padding:9px}thead{display:table-header-group}tr,figure{break-inside:avoid}h2{break-after:avoid}}"""
    by_storm_start=parts.index(h('Performance within each storm'))
    validation_start=parts.index(h('Validation and calibration'))
    coverage_start=parts.index(h('Which claims and storms qualified'))
    parts=parts[:by_storm_start]+parts[validation_start:coverage_start]+parts[by_storm_start:validation_start]+parts[coverage_start:]
    output='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Held-out Florida storms | NFIP text and radar</title><style>'+css+'</style></head><body>'+''.join(parts)+'</body></html>'
    (ROOT/'report.html').write_text(output)
    print('Report written with',len(each),'storm-model scores and',n,'claims.')


if __name__=='__main__':run()
