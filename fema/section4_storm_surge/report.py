"""Build the storm-surge experiment report from the scored and independently verified records."""
from html import escape
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
EV=ROOT/'evaluation'
LABEL={'baseline':'No-rain hybrid','selected':'Validation-selected surge rule','full':'Full fitted surge rule','fixed25':'Fixed 25% surge increase',
       'uniform_training':'Uniform multiplier from training','uniform_equal_budget':'Uniform, same total dollars','scalar':'Earlier uniform multiplier (1.27889×)',
       'uniform_within_storm':'Uniform, same dollars per storm'}
def read(p):return json.loads(p.read_text())
def amt(v):return f'${v:,.2f}'
def money(v):return ('−' if v<0 else '')+('${:,.3f}B'.format(abs(v)/1e9) if abs(v)>=1e9 else '${:,.2f}M'.format(abs(v)/1e6))
def change(v):return ('−' if v<0 else '+' if v>0 else '')+amt(abs(v))
def tab(cols,rows):
    head=''.join('<th scope="col">'+escape(str(x))+'</th>' for x in cols)
    body=''.join('<tr>'+''.join(('<th scope="row">'+escape(str(v))+'</th>') if i==0 else ('<td>'+escape(str(v))+'</td>') for i,v in enumerate(row))+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def p(t):return '<p>'+t+'</p>'
def links(arr):
    return p(' · '.join('<a href="'+escape(str(path),quote=True)+'">'+escape(name)+'</a>' for name,path in arr))
def h(t):return '<h2>'+escape(t)+'</h2>'

def main():
    audit=read(EV/'audit.json'); assert audit['status']=='PASS'
    model=read(ROOT/'model/freeze.json')
    s=pd.read_csv(EV/'summary.csv').set_index(['panel','arm'])
    by=pd.read_csv(EV/'by_storm.csv'); le=pd.read_csv(EV/'leave_one_out.csv')
    risks=pd.read_csv(EV/'trigger_bands.csv')
    coverage=pd.read_csv(ROOT/'inputs/coverage.csv')
    ctx=pd.read_csv(ROOT/'inputs/county_cutoff_forecasts.csv',dtype={'county_fips':str})
    budget=pd.read_csv(EV/'equal_dollar_comparison.csv').set_index('panel')
    base=s.loc[('test','baseline')];full=s.loc[('test','full')]
    later=s.loc[('later','full')]; laterbase=s.loc[('later','baseline')]
    correction=pd.read_csv(EV/'correction_sensitivity.csv').set_index('forecast').loc['corrected_full']
    parts=['<header><p class="course">Florida NFIP · Building-payment severity</p><h1>Can a storm-surge forecast identify claims to raise at intake?</h1><p class="sub">Archived coastal forecasts paired with the frozen no-rain hybrid.</p></header><main>']
    parts+=[p(f"<strong>The surge adjustment closed {money(full.gap_reduction)} of the {money(base.signed_gap)} historical shortfall ({full.pct_gap_closed:.2f}%).</strong> On {base.n:,} claims in twelve held-out storms, the full training-fitted increase lowered claim-weighted RMSE by {amt(-full.delta_claim_rmse)} and storm-weighted RMSE by {amt(-full.delta_storm_rmse)}. It qualified {base.triggered:,} claims ({base.triggered/base.n:.1%})."),
            p(f"Neither validation storm reached the six-foot trigger for any claim, so all strengths tied and the prespecified rule retained the original hybrid. On the later Isaias sample the experimental increase widened the absolute dollar gap by {money(-later.gap_reduction)}. The evidence supports retaining the hybrid as the default until the adjustment can be validated on additional storms with sufficiently high forecasts and mature payments."),
            h('Held-out storm results')]
    order=['baseline','selected','full','fixed25','uniform_training','uniform_equal_budget','scalar']
    def portfolio(panel, arms=order):
        return tab(['Forecast','Predicted','Observed − predicted','Gap closed','Claim RMSE','Storm RMSE','Joint pass'],
                [[LABEL[a],money(r.predicted),money(r.signed_gap),money(r.gap_reduction),amt(r.claim_rmse),amt(r.storm_rmse),'Reference' if a=='baseline' else 'Yes' if r.joint_pass else 'No']
                for a in arms for r in [s.loc[(panel,a)]]])
    parts+=[portfolio('test'),p(f"Observed payments totaled {money(base.observed)}. A positive signed gap is an underforecast. Claim-weighted RMSE gives every claim equal weight. Storm-weighted RMSE gives every cyclone equal weight in mean squared error before taking the square root. The matched test cases, baseline forecasts and held-out payments are identical across the rows.")]
    m=model['full_multiplier']; w=model['selected_weight']
    parts+=[h('What triggered an increase'),p(f"A claim qualifies when the upper end of an eligible, county-matched NHC forecast range reaches six feet above normally dry ground. This is an analyst-chosen threshold. One coastal segment need only include a reference point or a named bay assigned to the county. The range describes potential water height somewhere in that area. A missing local number leaves the hybrid forecast intact."),
        p(f"The model fitted one multiplier, {m:.5f}×, from 9,909 qualifying claims in four training storms. The multiplier minimizes squared dollar error with each storm weighted equally and is constrained to 1–2. The validation candidates applied 0%, 25%, 50%, 75% or 100% of the fitted increase. Selection required no increase in either unrounded validation RMSE, followed by the smallest absolute portfolio gap, with ties going to the smaller increase. All strengths gave identical results on Sally and Eta. The retained strength was {w:.0%}."),
        tab(['Panel','Storms','Claims','Numeric county match','At least 6 ft','Trigger rate'],[[label,int((z:=coverage[coverage.split.eq(k)]).storm.nunique()),f'{z.n.sum():,}',f'{z.numeric.sum():,}',f'{z.triggered.sum():,}',f'{z.triggered.sum()/z.n.sum():.1%}'] for k,label in [('train','Fit through 2018'),('validation','Select on 2020'),('test','2021–2024 test'),('later','2026 Isaias')]]),
        p('The comparison applies to Florida records with positive observed building payments. It measures conditional severity. The historical population is the earlier study’s complete-case panel, including claims with no local surge match. Storm identities partition and weight the claims. The lookup uses only county and time.')]
    b=budget.loc['test'];r=s.loc[('test','uniform_within_storm')]
    parts+=[h('Did geography help beyond raising the portfolio total?'),
          p(f"The full surge rule and a uniform increase spent the same additional {money(b.added_dollars)} on the twelve-storm portfolio. Relative to spreading those dollars across all claims in proportion to their hybrid forecasts, targeting changed claim-weighted RMSE by {change(b.gated_claim_rmse-b.equal_dollar_claim_rmse)} and storm-weighted RMSE by {change(b.gated_storm_rmse-b.equal_dollar_storm_rmse)}. Negative changes favor the surge rule."),
          p(f"A second diagnostic held each storm’s total increase fixed and redistributed that amount uniformly within the storm. Against this comparison, the full rule changed claim-weighted RMSE by {change(full.claim_rmse-r.claim_rmse)} and storm-weighted RMSE by {change(full.storm_rmse-r.storm_rmse)}. Both equal-dollar comparisons rely on the assembled batch of claims and serve only to assess allocation. The uniform multiplier estimated from training can be applied at individual intake."),
          tab(['2021–2024 surge group','Claims','Storms','Observed','Original forecast','Original gap','Full-rule increase'],
              [[v.band,f'{v.n:,}',v.storms,money(v.observed),money(v.baseline),money(v.baseline_gap),money(v.extra_dollars)] for v in risks[risks.panel.eq('test')].itertuples()])]
    parts+=[h('What happened in individual storms'),'<figure><img src="evaluation/storm_comparison.png" alt="Trigger rates and changes in individual storm RMSE for the full fitted surge rule"></figure>']
    hist=coverage[coverage.split.eq('test')].sort_values('n',ascending=False)
    rr=[]
    for z in hist.itertuples():
        a=by[(by.panel==z.storm_name)&(by.arm=='full')].iloc[0]
        rr.append([z.storm_name+' '+z.storm[-4:],f'{z.n:,}',f'{z.numeric:,}',f'{z.triggered:,}',money(a.gap_reduction),change(a.delta_claim_rmse),'Yes' if a.joint_pass else 'No'])
    parts.append(tab(['Storm','Claims','Numeric','Triggered','Absolute gap reduction','RMSE change','Joint pass'],rr))
    loo=le[le.arm.eq('full')]
    debby=by.loc[by.panel.eq('Debby') & by.arm.eq('full')].iloc[0]
    parts+=[p(f"Helene and Ian accounted for {sum(budget.loc['test/'+name].added_dollars for name in ['Helene','Ian'])/full.gap_reduction:.1%} of the added dollars. The full rule met all three criteria in Helene, Ian, Idalia and Milton. Debby’s eight increases raised its RMSE by {amt(debby.delta_claim_rmse)}. The remaining seven storms had no qualifying claims. The pooled rule still met all three criteria in {loo.joint_pass.sum()} of 12 comparisons omitting one storm at a time. These comparisons share most claims."),
          p(f"The hybrid’s earlier validation included openings through August 11, 2023. Among the {int(s.loc[('after original validation openings','full')].n):,} claims from storms beginning after that date, the full rule closed {s.loc[('after original validation openings','full')].pct_gap_closed:.2f}% of the gap and reduced both RMSEs. The archive-clock sensitivity below keeps the same fitted multiplier.")]
    parts+=[h('Validation and the later Isaias check'),portfolio('validation',['baseline','selected','full','fixed25']),
          p('Sally and Eta supplied 5,248 numeric county forecasts across 5,980 claims. None reached six feet, so validation provided no information about how well the adjustment works once triggered. The full fitted multiplier and the fixed 25% increase were specified before scoring.'),portfolio('later',['baseline','selected','full','fixed25','uniform_equal_budget']),
          p(f"On Isaias, {int(later.raised)} of {int(later.n)} claims received the increase. The hybrid already overpredicted by {money(laterbase.absolute_gap)}. The full rule increased that overprediction to {money(later.absolute_gap)} and raised RMSE by {amt(later.delta_claim_rmse)}. This is a material failure on the available payments."),
          p('Isaias contributes 152 positive-payment claims with only 24–40 days of follow-up from opening at the November 16, 2026 snapshot. A single storm gives the same RMSE under both weightings. The 2026 target uses approximate 2025 dollars under the earlier study’s CPI conversion. This panel accepts all qualifying named-event claims, including those lacking archived local surge matches. The earlier studies had already inspected 2021–2024 outcomes and the Isaias portfolio. These storms were held out of fitting and selection for this rule.'),
          p('No 2025 losses were used for fit, selection, or scoring. The earlier outcome-free inventory found no explicitly identified named tropical cyclone in the 2025 Florida claims.')] 
    test_inputs=pd.read_parquet(ROOT/'inputs/test_features.parquet',columns=['context_id','surge_ft'])
    case_counts=test_inputs.loc[test_inputs.surge_ft.ge(6),'context_id'].value_counts().rename('claims')
    one=ctx.merge(case_counts,left_on='context_id',right_index=True).sort_values(['claims','cutoff_utc','county_fips'],ascending=[False,True,True])
    if len(one):
        sample=one.iloc[0]
        parts+=[h('An auditable forecast match'),p(f"The most common triggered county and cutoff was shared by {int(sample.claims):,} test claims. At {escape(sample.cutoff_utc)}, county FIPS {sample.county_fips} matched “{escape(sample.segment)}”. The upper forecast was {sample.surge_ft:g} ft. The issue clock was {escape(sample.issued_utc)}, and the buffered availability was {escape(sample.available_utc)}."),links([('Archived source bulletin',sample.source_url),('Every county and cutoff','inputs/county_cutoff_forecasts.csv')])]
    parts+=[h('Information available at intake'),p('The cutoff is midnight UTC on the earlier of the opening day and the day after loss. This can precede the actual filing by hours or days. The archive covers Atlantic public advisories across concurrent systems, including intermediate updates. The latest eligible bulletin for each active cyclone must have been issued in the preceding 24 hours and must pass a one-hour publication buffer before the cutoff. A newer bulletin can remove a previous forecast. No realized water levels enter the features. Archive issuance approximates public availability. The public records do not preserve the carrier’s actual intake screen or bulletin receipt time.'),
            p('Geographic matching uses coastal segment names, reference locations, named water bodies, and county geography. When several eligible segments match, the county receives the highest upper bound. An unmatched or inland location can still have flood damage. Applying one coastal maximum to every matched claim in a county loses local elevation, distance to water and the footprint of actual inundation.'),
            p(f"One Helene correction retained its original printed issue time. The primary cross-source timing rule suppressed the bulletin. Its confirmed transmission at 22:26 UTC on September 24, 2024 cleared the buffer by 23:26 UTC. Restoring the bulletin in a separate sensitivity qualified 81 additional claims and produced a historical gap of {money(correction.gap)}, claim RMSE of {amt(correction.claim_rmse)} and storm RMSE of {amt(correction.storm_rmse)}. All three still improved against the hybrid. Payment and intake fields come from a retrospective administrative snapshot."),
            links([('Corrected Helene issue time','archive/helene_correction_receipt.json'),('Correction sensitivity scores','evaluation/correction_sensitivity.csv')]),
            links([('NHC surge product definitions','https://www.nhc.noaa.gov/surge/products.php'),('Source inventory','archive/advisories.csv'),('Forecast segments','archive/segments.csv'),('Time-selected bulletins','archive/active_forecasts.csv'),('Geographic matches','geography/segment_counties.csv'),('Crosswalk rules and shoreline sources','geography/README.md'),('Archive verification','archive/audit.json'),('Geography checks','geography/spatial_audit.json')]),
            h('Reproduction and independent checks'),p(f"Independent calculations reconstructed {audit['county_cutoffs_reconstructed']:,} county-cutoff values and completed {audit['numeric_checks']:,} comparisons against the published totals, RMSEs and storm results. The later and historical observed payments were checked by claim ID. The model freeze and both sets of feature-only forecasts were committed before the evaluation joined payments."),
            links([('Study design','protocol.json'),('Data and hashes','inputs/receipt.json'),('Model design','model/design.json'),('Frozen parameters','model/freeze.json'),('Validation grid','model/validation_grid.csv'),('Test forecast receipt','model/test_forecast_receipt.json'),('2026 forecast receipt','model/later_forecast_receipt.json')]),
            links([('All score tables','evaluation/summary.csv'),('Per-storm scores','evaluation/by_storm.csv'),('Leave-one-out results','evaluation/leave_one_out.csv'),('Equal-dollar controls','evaluation/equal_dollar_comparison.csv'),('Scored 2021–2024 claims','evaluation/test_pairs.parquet'),('Scored Isaias claims','evaluation/later_pairs.parquet'),('Model replay','model/verification.json'),('Independent audit','evaluation/audit.json')]),'</main>']
    css="""*{box-sizing:border-box}body{background:#fcfbf7;color:#20312d;font:17px/1.55 -apple-system,BlinkMacSystemFont,'Arial',sans-serif;margin:0}header,main{max-width:1090px;margin:auto;padding:28px 38px}header{padding-top:44px;border-bottom:3px solid #296756}.course{color:#357362;font-weight:650;margin:0 0 10px}h1,h2{font-family:Georgia,serif;color:#163b30;line-height:1.13}h1{font-size:clamp(32px,5vw,51px);max-width:860px;margin:0}h2{font-size:28px;margin:34px 0 10px}.sub{font-size:20px;margin-bottom:0}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:7px 8px;border-bottom:1px solid #ccd6d1;text-align:right}th:first-child{text-align:left}thead{background:#e2ece5}tbody tr:nth-child(even){background:#f1f4ef}figure{margin:22px 0}img{display:block;max-width:100%;height:auto}a{color:#166755;text-underline-offset:2px}@media(max-width:680px){header,main{padding:20px 15px}table{font-size:13px}}@media print{body{background:white;font-size:11pt}header,main{padding:8px;max-width:none}h2{break-after:avoid}figure,tr{break-inside:avoid}}"""
    out='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Testing storm-surge forecasts at claim intake</title><style>'+css+'</style></head><body>'+''.join(parts)+'</body></html>'
    (ROOT/'report.html').write_text(out)
if __name__=='__main__':main()
