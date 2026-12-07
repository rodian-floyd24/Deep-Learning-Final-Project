"""Render the follow-up from the recomputed paired scores."""
from pathlib import Path
from html import escape

import pandas as pd

HERE=Path(__file__).resolve().parent
DOLLAR=lambda v:f'${v:,.2f}'
PERCENT=lambda v:f'{v:.2%}'


def table(headers, rows):
    head=''.join('<th scope="col">'+escape(str(h))+'</th>' for h in headers)
    body=''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def report():
    summary=pd.read_csv(HERE/'results/primary_validation_scores.csv').set_index('model')
    scores=pd.read_csv(HERE/'results/validation_diagnostics.csv')
    months=pd.read_csv(HERE/'results/month_sensitivity.csv')
    summary=summary.sort_values('rmse')
    nn_names=[name for name in summary.index if name not in ('Original MLP','Frozen Gamma') and 'log-linear' not in name.lower()]
    winner=summary.loc[nn_names].rmse.idxmin()
    linear=summary.loc[[n for n in summary.index if 'log-linear' in n.lower()]].rmse.idxmin()
    old,gamma=summary.loc['Original MLP'],summary.loc['Frozen Gamma']
    w=summary.loc[winner]
    def vs(score,base):
        diff=base-score
        return f'{DOLLAR(abs(diff))} ({abs(diff/base):.2%}) '+('lower' if diff>0 else 'higher' if diff<0 else 'different')
    top=scores[scores.primary].set_index(['model','group'])
    small='Small neural correction, coverage inputs'
    rich='Small neural correction, coverage + policy inputs'
    control=summary.at['Log-linear correction, coverage inputs','rmse']-summary.at['Log-linear correction, coverage + policy inputs','rmse']
    policy_sens=scores[(scores.model.isin([small,rich]))&(scores.group=='All claims')].pivot(index='seed',columns='model',values='rmse')
    policy_diff=policy_sens[small]-policy_sens[rich]
    broad=[(n,DOLLAR(r.rmse),DOLLAR(r.mae),PERCENT(r.ratio),f'{r.rmse_gain_vs_gamma:+,.2f}') for n,r in summary.iterrows()]
    decision=f'{winner} had the lowest primary neural validation RMSE at {DOLLAR(w.rmse)}, {vs(w.rmse,old.rmse)} than the original MLP and {vs(w.rmse,gamma.rmse)} than frozen Gamma.'
    if w.rmse==gamma.rmse:
        decision=f'{winner} matched Gamma at {DOLLAR(w.rmse)} and improved on the original MLP by {DOLLAR(old.rmse-w.rmse)}.'
    stand_names=['Original MLP, finer checkpoints','Positive MLP, MSE','Positive MLP, Gamma loss']
    stand_best=summary.loc[stand_names].rmse.idxmin()
    hybrids=['Gamma + neural correction, Gamma loss','Gamma + neural correction, MSE']
    hybrid_best=summary.loc[hybrids].rmse.idxmin()
    names=list(dict.fromkeys(['Original MLP','Frozen Gamma',winner,rich,stand_best,hybrid_best,linear]))
    grouped=[]
    for name in names:
        get=lambda k:top.loc[(name,k)]
        grouped.append([name,DOLLAR(get('2019').rmse),DOLLAR(get('2020').rmse),PERCENT(get('Multiple insured units').ratio),
                        DOLLAR(get('P99 and above').rmse),PERCENT(get('P99 and above').sse_share)])
    stress=months[(months.model==winner)&(months.seed==42)]
    max_month=stress.loc[stress.gamma_minus_model_sse_omitted.idxmax()]
    winner_bands=top.loc[winner]
    largest=winner_bands.loc[['Below P90','P90 to below P99','P99 and above'],'gamma_minus_model_sse'].abs().idxmax()
    driver=winner_bands.loc[largest,'gamma_minus_model_sse']
    year_gains=[winner_bands.loc[yr,'rmse_gain_vs_gamma'] for yr in ['2019','2020']]
    contributions=table(['Validation severity band','Claims','Gamma minus candidate SSE (billions of dollars squared)'],
          [(name,int(winner_bands.loc[name,'n']),f"{winner_bands.loc[name,'gamma_minus_model_sse']/1e9:+,.2f}") for name in ['Below P90','P90 to below P99','P99 and above']])
    funds=top.loc['Original MLP','Multiple insured units']
    scenario=f"When {max_month.omitted_month} is omitted after fitting, the Gamma-minus-candidate RMSE difference is {max_month.remaining_rmse_gain_vs_gamma:+,.2f} dollars on the remaining validation claims."
    seeds=scores[scores.group.eq('All claims') & (scores.seed>0)].pivot(index='model',columns='seed',values='rmse')
    repeat=table(['Neural specification','Seed 42 RMSE','Seed 43 RMSE','Seed 44 RMSE'],[[k,*[DOLLAR(row.get(s)) if pd.notna(row.get(s)) else '—' for s in (42,43,44)]] for k,row in seeds.iterrows() if pd.notna(row.get(43))])
    path=HERE/'neural_improvement_review.html'
    css='''body{margin:auto;max-width:1050px;padding:2.2rem clamp(1rem,4vw,3rem);font:17px/1.55 Georgia,serif;color:#24333a;background:#fff}h1,h2,h3,th{font-family:system-ui,sans-serif;line-height:1.2}h1{font-size:2.1rem;color:#124e56}h2{margin-top:2rem;font-size:1.45rem;border-top:1px solid #c7d4d4;padding-top:.8rem}a{color:#146570;overflow-wrap:anywhere}.scroll{overflow-x:auto;margin:1rem 0}table{border-collapse:collapse;width:100%;font:14px/1.4 system-ui,sans-serif}th,td{text-align:right;padding:.45rem .55rem;border-bottom:1px solid #dbe4e4}th{background:#edf3f2}th:first-child,td:first-child{text-align:left;min-width:10rem}td:not(:first-child){white-space:nowrap}p{max-width:92ch}'''
    html=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Improving the Florida NFIP severity network</title><style>{css}</style></head><body><main>
<h1>Improving the Florida NFIP severity network</h1>
<p><strong>{escape(decision)}</strong> The target is expected positive, observed building payment per Florida claim in constant 2025 dollars. Every comparison uses the same 7,805 validation IDs and dollar RMSE. Each fit used the 98,832 claims from 2000–2018. This is exploratory work following the original 2021–2023 evaluation. That period had already been examined, and the development validation set has been reused for selection.</p>
<h2>What changed on validation</h2>
{table(['Model','RMSE','MAE','Predicted / observed dollars','RMSE gain vs Gamma ($)'],broad)}
<p>Positive gains mean lower dollar RMSE than frozen Gamma. Neural comparisons use seed 42 as specified before fitting. The two log-linear comparisons use deterministic training fits. The same labels below refer to the same models.</p>
<h2>Which changes earned their place?</h2>
<p><strong>Checkpoint timing and severity loss.</strong> All eight original MLP configurations reached their minimum validation RMSE at the end of epoch one. Quarter-epoch checkpoints let the model stop during that first pass. With the original weights and optimizer initialization, the first-epoch predictions matched the published values exactly. The finer search selected update 484, about 1.25 epochs, and gave {DOLLAR(summary.loc[stand_names[0],'rmse'])} RMSE. Its MAE rose to {DOLLAR(summary.loc[stand_names[0],'mae'])}. The matched positive-output networks both started at the training mean. With scaled MSE the RMSE was {DOLLAR(summary.loc[stand_names[1],'rmse'])}. With Gamma loss it was {DOLLAR(summary.loc[stand_names[2],'rmse'])}. This last pair isolates the effect of the loss under a common softplus output and initialization. Both target a conditional arithmetic mean. Gamma deviance penalizes proportional errors, while the validation criterion still penalizes large dollar misses quadratically.</p>
<p><strong>Start at the actuarial estimate.</strong> The frozen Gamma model supplies a positive claim-level starting prediction. A zero-initialized, eight-hidden-unit network learns a multiplier between 0.5 and 2. The zero-update checkpoint is exactly Gamma. The positive Gamma-deviance fit retained {int(pd.read_csv(HERE/'gamma_residual/run_01/scores.csv').query('seed == 42 and objective == "gamma_deviance"').iloc[0].best_step)} minibatch updates at seed 42. Using the same 115 original inputs, the best primary version was {escape(hybrid_best)} at {DOLLAR(summary.at[hybrid_best,'rmse'])}. This tests whether nonlinear adjustments to an established severity model are useful. The MSE-trained correction selected the starting Gamma prediction at seed 42. A related design has been studied for insurance frequency and severity. <a href="https://doi.org/10.1080/10920277.2025.2451860">Insurance neural-network benchmark study</a>.</p>
<p><strong>Give the network the size and type of the insurance contract.</strong> The original MLP predicted {PERCENT(funds.ratio)} of observed dollars on {int(funds.n)} validation claims representing multiple insured units. These accounted for {PERCENT(funds.sse_share)} of its squared error. The matched six-unit networks both start at Gamma and receive its log prediction and the building coverage amount. The augmented model also sees log insured-unit count and condominium coverage type, including the distinction between an individual unit and a master policy. Both arms have the same optimization, bounded output and checkpoint rules. At seed 42, the policy arm scored {DOLLAR(summary.at[rich,'rmse'])} and its matched control scored {DOLLAR(summary.at[small,'rmse'])}. Across the three seeds the augmented arm beat the control in {int((policy_diff>0).sum())} of 3 comparisons. The best checkpoints on the policy arm were at updates {', '.join(str(n) for n in pd.read_csv(HERE/'policy_features/run_01/metrics.csv').query("arm == 'policy'").best_update)} for seeds 42, 43 and 44 respectively. At update zero, both models return the frozen Gamma estimate. These retrospective policy fields need verification against the policy in force at prediction time. <a href="../provenance/data_dictionary.csv">Frozen FEMA field definitions</a>.</p>
<p><strong>Check whether a simpler correction suffices.</strong> A conventional Gamma-offset regression uses the same transforms, data, Gamma loss and log-correction penalty. Its log multiplier is linear, it has no multiplier bound, and it fits on training to convergence. With the new policy fields its RMSE was {DOLLAR(summary.at['Log-linear correction, coverage + policy inputs','rmse'])}, {DOLLAR(abs(control))} {'below' if control>0 else 'above'} its own control. For a closer early-stopping comparison we also scaled each fitted log-linear correction from zero (Gamma) to its full value in 0.05 increments and selected the validation RMSE minimum. This exploratory shrinkage control was specified after observing the full-fit scores. The best log-linear arm across both procedures was {escape(linear)} at {DOLLAR(summary.at[linear,'rmse'])}. The shrinkage control with policy terms retained 15% of its fitted adjustment. The leading seed-42 neural model’s RMSE was {vs(w.rmse,summary.at[linear,'rmse'])} than the best simple correction. This difference also reflects optimization and early stopping.</p>
<h2>Where the validation result holds</h2>
{table(['Model','2019 RMSE','2020 RMSE','Multi-unit predicted / observed','Top-band RMSE','Top-band share of model SSE'],grouped)}
<p>2019 contributed {int(top.loc[winner,'2019'].n):,} records and 2020 contributed {int(top.loc[winner,'2020'].n):,}. The upper band contains only {int(top.loc[winner,'P99 and above'].n)} validation claims at or above the original training P99. The original training P90 and P99 were $125,174.16 and $426,075.97. Outcome-defined tails are retrospective. Aggregate calibration within a knowable policy group addresses a different question from how often a conditional mean undershoots an extreme realized claim.</p>
{contributions}
<p>The signed contributions above use Gamma and the lowest-RMSE primary neural candidate. All 38 upper-band claims were still underpredicted by both the hybrid and Gamma. The largest absolute contribution was the {largest} band, which favored {'the neural candidate' if driver>0 else 'Gamma'}. The Gamma-minus-candidate RMSE differences were {year_gains[0]:+,.2f} dollars in 2019 and {year_gains[1]:+,.2f} dollars in 2020. {escape(scenario)} The omitted month contributed the largest positive squared-error difference, or the least negative if every month favored Gamma. This fixed-prediction sensitivity check measures concentration across calendar months. A month may contain several events, and one event may span months.</p>
{repeat}
<p>The Gamma-loss hybrid improved on Gamma for seeds 42 and 43. At seed 44 it retained Gamma unchanged. Allowing a zero-update checkpoint guarantees a validation tie or gain against the anchor on the period used to select it. Seed variation describes sensitivity to initialization and training order. It does not quantify uncertainty from selecting among models on these same claims. Training and validation were chronologically separated throughout.</p>
<h2>What to carry forward</h2>
<p>Keep the Gamma-deviance hybrid as the neural candidate. It improves both validation RMSE and MAE over the published MLP. Its primary RMSE advantage over the best shrunk log-linear correction was only $41.95 per claim. That margin, and the reversal between validation years, favor testing both approaches on fresh storms before choosing the more complex one. If the course calls for a standalone network, retain the positive-output Gamma-loss MLP as that candidate.</p>
<p>Evaluate the leading specification alongside original Gamma and the simpler policy correction on predeclared, event-separated periods. For historical development, use rolling-origin folds, refit all preprocessing and offsets inside each training fold, and report dollar RMSE, MAE, the aggregate ratio and large-claim contributions. For an independent performance claim, freeze settings and collect a later, previously unused loss cohort with a consistent observation window for payments.</p>
<p>Add an event-intensity signal next. A concrete candidate is 24- and 72-hour rainfall near loss, aggregated by tract or county and limited to data available by a specified claim-intake cutoff. Compare otherwise identical models on the same records. Stage IV starts in January 2002. Its archive may contain later revisions, so verify release times or use a documented operational lag. Rounded public locations support area-level exposure estimates. Rainfall also misses coastal surge. Where appropriate, supplement it with contemporaneous gauge levels using a fixed station and datum rule. Avoid adjuster-assessed water depth and final damage estimates as claim-intake inputs. <a href="https://gdex.ucar.edu/datasets/d507005/">NOAA / NCAR precipitation archive</a> · <a href="https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data">FEMA location guidance</a> · <a href="https://api.tidesandcurrents.noaa.gov/api/prod/">NOAA water-level products</a>.</p>
<p>The original network overpredicted total validation dollars by 10.85% and accounted for only 41.63% of the previously published test dollars. That reversal makes a single upward rescaling poorly supported. Any future calibration rule should use development data and be evaluated across storms and years before use.</p>
<h2>Reproducible evidence</h2>
<p><a href="results/primary_validation_scores.csv">Primary comparison</a> · <a href="results/validation_diagnostics.csv">Every model, seed, subgroup and tail band</a> · <a href="results/month_sensitivity.csv">Leave-one-month-out results</a> · <a href="compare.py">Paired recomputation</a> · <a href="gamma_residual/README.md">Reproduce the leading neural fit</a> · <a href="standalone/README.md">Reproduce the standalone comparison</a>.</p>
<p><a href="standalone/plan.json">Standalone design</a> · <a href="gamma_residual/design.json">Gamma residual design</a> · <a href="policy_features/design.json">Policy-feature design</a> · <a href="linear_control/design.json">Log-linear control design</a> · <a href="../section4/runs/neural_01/section_4_neural_model.html">Published Section 4</a>.</p>
</main></body></html>"""
    path.write_text(html,encoding='utf-8')
    print(decision)


if __name__=='__main__':
    report()
