"""Render the large-claim experiment from the published paired comparison and audits."""
import csv
import hashlib
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'comparison'
MODEL = HERE / 'models/run_01'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dollars(v, precision=2):
    sign='−' if v<0 else ''
    return f'{sign}${abs(v):,.{precision}f}'


def percent(v):
    return f'{100*v:,.2f}%'


def signed(v):
    return ('+' if v>0 else '')+dollars(v)


def table(headers, rows):
    head=''.join(f'<th scope="col">{escape(str(v))}</th>' for v in headers)
    body=[]
    for row in rows:
        cells=f'<th scope="row">{escape(str(row[0]))}</th>'+''.join(f'<td>{escape(str(v))}</td>' for v in row[1:])
        body.append('<tr>'+cells+'</tr>')
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def link(path,label):
    assert (HERE/path).is_file(),path
    return f'<a href="{escape(path)}">{escape(label)}</a>'


def comparison_table(m):
    return table(['Model','Predicted dollars','Observed − predicted','Share predicted','RMSE','MAE'],
                 [[label,dollars(m[key+'predicted']),dollars(m[key+'shortfall']),percent(m[key+'predicted_share']),
                   dollars(m[key+'rmse']),dollars(m[key+'mae'])] for label,key in [('Frozen no-rain hybrid','base_'),('Large-claim adjustment','adj_')]])


def main():
    result=read(OUT/'results.json')
    receipt=read(OUT/'receipt.json')
    for name,h in receipt['outputs'].items(): assert digest(OUT/name)==h
    checks=read(HERE/'audit/fresh_scores.json')
    assert checks['status']=='PASS'
    m=result['summary']
    source=read(HERE/'claims/prepared/fresh_manifest.json')
    meta=source['metadata']
    q=result['risk_gate_threshold']
    u=result['threshold']
    w=result['weight']
    passed=m['joint_pass']
    gap=m['gap_reduction']
    change=m['rmse_change']
    initial='underpredicted' if m['base_shortfall']>0 else 'overpredicted' if m['base_shortfall']<0 else 'matched'
    remaining='shortfall' if m['adj_shortfall']>0 else 'excess' if m['adj_shortfall']<0 else 'difference'
    direction='narrowed' if gap>0 else 'widened' if gap<0 else 'left unchanged'
    err_move='rose' if change>0 else 'fell' if change<0 else 'was unchanged'
    summary=(f'The adjustment {direction} the absolute gap in total dollars'
             + (f' by {dollars(abs(gap))}' if gap else '')
             + f'. Per-claim RMSE {err_move}'
             + (f' by {dollars(abs(change))}' if change else '') + '.')
    title='The adjustment passed both criteria.' if passed else 'The adjustment missed the joint criterion.'
    if abs(m['adj_shortfall'])<.005:
        residual='The adjusted forecast matched the observed total to the cent.'
    else:
        residual=f'The adjusted forecast retained a {remaining} of {dollars(abs(m["adj_shortfall"]))}.'
    report_fraction=''
    if m['fraction_gap_removed'] is not None:
        f=m['fraction_gap_removed']
        report_fraction=(f'The absolute gap was {percent(abs(f))} '+('smaller' if f>0 else 'larger' if f<0 else 'different')+' than the baseline gap.') if f else 'The absolute gap was unchanged.'
    groups=list(csv.DictReader((OUT/'groups.csv').open()))
    tails={r['group']:r for r in groups if r['grouping']=='realized_large'}
    group_table=table(['Observed payment','Claims','Forecasts raised','Change in predicted dollars','Baseline RMSE','Adjusted RMSE'],[
        [label, int(tails[tag]['n']),int(tails[tag]['raised']),
         signed(float(tails[tag]['adj_predicted'])-float(tails[tag]['base_predicted'])),
         dollars(float(tails[tag]['base_rmse'])),dollars(float(tails[tag]['adj_rmse']))] for tag,label in [('False','At or below training P95'),('True','Above training P95')] if tag in tails])
    leave=list(csv.DictReader((OUT/'sensitivity.csv').open()))
    modal=next(r for r in leave if r['grouping']=='exclude_modal_date')
    months=[r for r in leave if r['grouping']=='exclude_loss_month']
    n_pass=sum(r['joint_pass']=='True' for r in months)
    uncertainty=table(['Sensitivity','Remaining claims','Absolute gap reduction','Change in RMSE','Met both criteria'],[
        ['Full year',m['n'],signed(gap),signed(change),'Yes' if passed else 'No'],
        ['Omit '+modal['group'],int(modal['n']),signed(float(modal['gap_reduction'])),signed(float(modal['rmse_change'])),'Yes' if modal['joint_pass']=='True' else 'No']])
    links=' · '.join(link(p,l) for p,l in [
        ('protocol.json','Prespecified test'),('models/design.json','Model specification'),('models/run_01/model_freeze.json','Model freeze'),
        ('models/run_01/validation_grid.csv','Validation weights'),('models/run_01/validation_replay.json','Prediction replay'),
        ('claims/prepared/fresh_manifest.json','Claim counts and maturity'),('audit/cohort.json','Independent cohort check'),
        ('comparison/portfolio.csv','Portfolio metrics'),('comparison/groups.csv','Subgroup metrics'),('comparison/sensitivity.csv','All omission tests'),
        ('comparison/paired_fresh.parquet','Paired forecasts and payments'),('comparison/receipt.json','Scoring receipt'),('audit/fresh_scores.json','Independent score check')])
    dev_info=development()
    check=read(HERE/'audit/direction.json')
    assert check['paired_sha256']==receipt['outputs']['paired_fresh.parquet']
    algebra=''
    if check['linear']>=0 and check['quadratic']>0:
        algebra=(f'<p><strong>Could a smaller correction have preserved RMSE?</strong> A check after scoring shows that any positive multiple '
                 f'of these same claim-specific increases would have raised 2025 squared error. With <i>t</i> multiplying the tested increases, '
                 f'the change in total squared error was {check["linear"]/1e9:.3f}<i>t</i> + {check["quadratic"]/1e9:.3f}<i>t</i>² '
                 f'in billions of squared dollars. Both coefficients are positive. A different choice of which claims to raise would be a different model. '
                 f'{link("audit/direction.json","Calculation from frozen forecasts")}.</p>')
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Large-claim adjustment for Florida flood insurance payments</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;color:#192f38;background:#fff;font:17px/1.55 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:42px clamp(16px,4vw,55px) 65px}} header{{border-top:5px solid #075e62;padding-top:20px}}
h1,h2{{font:normal 2.6rem/1.14 Georgia,serif;color:#173844}}h1{{margin:.3em 0}}h2{{font-size:1.65rem;margin:1.65em 0 .5em}}p{{max-width:90ch;margin:.55em 0}}.context,.note{{color:#48636c}}.lead{{font-size:1.22rem}}
.table{{max-width:100%;overflow:auto;margin:15px 0}}table{{border-collapse:collapse;width:100%;font-size:.92rem;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 11px;text-align:right;border-bottom:1px solid #ccd7d8;white-space:nowrap}}th:first-child{{text-align:left}}thead{{background:#eaf2f1}}a{{color:#005e66}}footer{{margin-top:34px;border-top:1px solid #c6d5d3}}footer p{{line-height:1.9}}@media(max-width:600px){{main{{padding-top:22px}}h1{{font-size:2rem}}}}
</style></head><body><main>
<header><p class="context">Florida NFIP · Fresh loss year 2025</p><h1>Can a large-claim adjustment close the payment gap?</h1>
<p class="lead"><strong>{title}</strong> {summary} {residual}</p></header>
<section><h2>Portfolio dollars and claim-level error</h2>
<p>The {m['n']:,} eligible building claims had {dollars(m['base_observed'])} in observed positive payments. The frozen baseline {initial} the total. {report_fraction} All amounts are in 2025 US dollars.</p>
{comparison_table(m)}
<p class="note">A positive shortfall means underprediction. Success required a strictly smaller absolute shortfall and a claim-level RMSE no higher than the baseline, evaluated before rounding. Both models scored the same claims.</p></section>
<section><h2>Which claims received more dollars?</h2>
<p>The adjustment raised {result['raised']} forecasts by a total of {dollars(result['added_dollars'])}. Its intake risk score put {result['high_risk']} claims at or above the high-risk cutoff. Of the {result['realized_above_threshold']} claims with an observed payment above the historical threshold of {dollars(u)}, {result['gated_above_threshold']} reached the risk cutoff and {result['raised_above_threshold']} received an increase. The largest increase on one forecast was {dollars(result['largest_adjustment'])}.</p>
{group_table}{algebra}<p class="note">The realized payment bands are retrospective diagnostics. At prediction time an observed payment is unavailable.</p></section>
<section><h2>Dependence on the loss period</h2>
<p>{result['modal_date_claims']} of the {m['n']} claims share the {result['modal_date']} loss date. The FEMA event identifiers are unpopulated throughout this cohort. The month-by-month sensitivity drops one entire loss month and recomputes both endpoints on the rest. The adjustment met both criteria in {n_pass} of {len(months)} such exclusions. These comparisons reuse claims and describe sensitivity within 2025.</p>{uncertainty}
<p>FEMA reported {source['all_loss_records']:,} Florida records with 2025 loss dates and {source['positive_loss_records']:,} with positive building payments. All positive records had usable intake dates. The November 16, 2026 snapshot provided {int(meta['opening_to_snapshot']['min_days'])}–{int(meta['opening_to_snapshot']['max_days'])} days of follow-up from opening. {meta['intake_after_loss_year_end']} claims opened in 2026. Payments can develop further. The older 2024 rainfall comparison scored 62,762 claims and was dominated by two hurricanes, so its aggregate shortfall need not recur. <a href="../section4_rainfall/report.html">2024 comparison</a>.</p></section>
<section><h2>How the correction was learned</h2>
<p>The baseline uses the original no-rain Gamma–neural hybrid weights. Those weights were trained on 55,262 historical claims with qualifying weather records. The new experiment could score every intake-valid positive claim because its predictors require no weather. A replay on the original validation claims checked that scoring reproduced the saved baseline.</p>
<p>Training claims supplied the 95th-percentile threshold. The adjustment estimates the expected payment capped at that threshold, then adds the probability of exceeding it multiplied by mean excess given an exceedance. Predictors include the frozen baseline, nominal building coverage, policy count, occupancy and condominium type. The risk gate uses the training 80th percentile of predicted exceedance probability ({percent(q)}). For a high-risk claim where the two-part estimate exceeded the baseline, the model added {percent(w)} of the difference. All other forecasts retained their baseline value.</p>
{dev_info}
<p>All model and weight choices preceded the 2025 outcome join. The public policy features and payments come from a retrospective FEMA extract. The study estimates payment severity conditional on an observed positive payment. It does not estimate claim frequency, unpaid claims or an ultimate reserve. <a href="claims/README.md">Data source and cohort rules</a>.</p></section>
<footer><h2>Reproduce the comparison</h2><p>{links}</p></footer></main></body></html>"""
    path=HERE/'report.html'
    tmp=path.with_suffix('.partial')
    tmp.write_text(html,encoding='utf-8')
    tmp.replace(path)


def development():
    f=read(MODEL/'model_freeze.json')
    train=f['cohorts']['train']['analytic_rows']
    val=f['cohorts']['validation']['analytic_rows']
    base, adj=f['validation_baseline'],f['validation_adjusted']
    selection=('Among the nonzero weights whose RMSE did not exceed the baseline, validation selected the one with the smallest absolute dollar gap.'
               if f['qualifying_validation_weight_exists'] else
               'Every nonzero weight increased validation RMSE. The prespecified fallback selected the nonzero weight with the smallest validation RMSE.')
    both='met both criteria' if f['both_validation_aims_met'] else 'did not meet both criteria'
    return (f'<p>The correction used {train:,} intake-valid training claims from 2000–2018, including '
            f'{f["training_tail_count"]:,} payments above the threshold. Selection used {val:,} validation claims from 2019–2020. '
            f'{selection} The selected correction {both} on validation. Baseline and adjusted validation '
            f'RMSEs were {dollars(base["rmse"])} and {dollars(adj["rmse"])}. Corresponding absolute dollar gaps were '
            f'{dollars(base["abs_gap"])} and {dollars(adj["abs_gap"])}. The 2021–2024 outcomes played no role in fitting or weight selection. '
            f'The recognition that large payments were a challenge came from the earlier experiments.</p>')


if __name__=='__main__':
    main()
