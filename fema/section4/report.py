"""Render the rubric-aligned paper and notebook from the saved joint comparison."""
import base64
from pathlib import Path

import markdown
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd

from section4.diagnostics import BANDS, COUNTS, MODELS, PERIODS, collect, get_json

COLORS={'OLS':'#547084','Gamma':'#a95325','MLP':'#006e6a'}
FIGURES=['01_learning.png','02_errors.png','03_tail_contributions.png','04_calibration.png']
FIGURE_LABELS=['Learning curves and checkpoint selection','Projected dollar errors by model and period',
               'Signed contributions to the Gamma–MLP error difference','Observed and predicted mean payments by training-defined bin']


def save_plot(fig,folder,i):
    fig.savefig(folder/FIGURES[i],dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def k_label(ax,axis='y'):
    target=ax.yaxis if axis=='y' else ax.xaxis
    target.set_major_formatter(FuncFormatter(lambda x,_: f'{x/1000:,.0f}k' if x else '0'))


def make_figures(out,summary,paired,cal,history,winner):
    directory=out/'figures';directory.mkdir(exist_ok=True)
    select=history[history.seed.eq(42)].sort_values('epoch')
    chosen=select[select.candidate_id==winner['candidate_id']]
    if len(chosen)!=winner['epochs']:
        raise ValueError('Winning epoch history incomplete')
    best=chosen.sort_values(['validation_rmse','epoch']).iloc[0]
    assert best.epoch==winner['best_epoch']
    np.testing.assert_allclose(best.validation_rmse,winner['best_validation_rmse'],rtol=1e-12)
    fig,axes=plt.subplots(1,2,figsize=(11.0,4.4),layout='constrained')
    ax=axes[0]
    for cid,data in select.groupby('candidate_id'):
        is_winner=cid==winner['candidate_id']
        ax.plot(data.epoch,data.validation_rmse,color=COLORS['MLP'] if is_winner else '#acb9bf',linewidth=2.0 if is_winner else .95,
                label='Selected configuration' if is_winner else None,zorder=3 if is_winner else 1)
    ax.set_title('Validation RMSE across the seed-42 grid',loc='left')
    ax.legend(frameon=False);ax.set_ylabel('RMSE (2025 USD)')
    ax=axes[1]
    for name,color in [('train_rmse','#405973'),('validation_rmse',COLORS['MLP'])]:
        ax.plot(chosen.epoch,chosen[name],color=color,label='Training' if name=='train_rmse' else 'Validation',linewidth=1.8)
    ax.axvline(int(best.epoch),color='#a95325',ls='--',lw=1,label='Frozen epoch')
    ax.scatter([best.epoch],[best.validation_rmse],c=COLORS['MLP'],s=29)
    ax.set_title('Selected network in inference mode',loc='left');ax.legend(frameon=False)
    for ax in axes:
        ax.set_xlabel('Completed epoch');k_label(ax);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='y',alpha=.18)
    save_plot(fig,directory,0)

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),sharey=True,layout='constrained')
    pos=np.arange(2)
    for ax,split in zip(axes,PERIODS):
        subset=summary[summary.split==split].set_index('model')
        for j,model in enumerate(MODELS):
            ax.bar(pos+(j-1)*.24,subset.loc[model,['rmse','mae']].to_numpy(float),width=.22,color=COLORS[model],label=model)
        ax.set_xticks(pos,['RMSE','MAE']);ax.set_title(split.capitalize(),loc='left')
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);k_label(ax)
    axes[0].set_ylabel('Error (2025 USD)');axes[1].legend(frameon=False,ncols=3,fontsize=9)
    save_plot(fig,directory,1)

    fig,axes=plt.subplots(1,2,figsize=(10.5,3.9),sharey=True,sharex=True,layout='constrained')
    for ax,split in zip(axes,PERIODS):
        rows=paired[paired.split==split].set_index('band').loc[list(BANDS)]
        # Divide by the same split denominator to compare mean-square contributions.
        v=rows.contribution_to_mse_change.to_numpy()/1e6
        ax.barh(range(3),v,color=np.where(v>=0,COLORS['MLP'],COLORS['Gamma']),height=.53)
        ax.set_yticks(range(3),list(BANDS));ax.axvline(0,color='#263a46',lw=.9)
        ax.set_title(split.capitalize(),loc='left');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.supxlabel('Contribution to Gamma MSE minus MLP MSE (millions of squared 2025 dollars per claim)',fontsize=10)
    save_plot(fig,directory,2)

    fig,axes=plt.subplots(3,2,figsize=(12.0,9.2),sharey=True,layout='constrained')
    for j,model in enumerate(MODELS):
        for k,split in enumerate(PERIODS):
            ax=axes[j,k];tab=cal[(cal.model==model)&(cal.split==split)].sort_values('bin')
            ax.plot(tab.bin,tab.observed_mean,'o-',color='#192e42',label='Observed',ms=4)
            ax.plot(tab.bin,tab.predicted_mean,'s--',color='#ad5327',label='Predicted',ms=3)
            ax.set_xticks(tab.bin,[f'{i}\n{n:,}' for i,n in zip(tab.bin,tab.n)],fontsize=7.5)
            ax.set_title(f'{split.capitalize()} · {model}',loc='left')
            ax.grid(axis='y',alpha=.16);k_label(ax);ax.set_ylim(0,cal[['predicted_mean','observed_mean']].max().max()*1.12)
            if k==0:ax.set_ylabel('Mean (2025 USD)')
    axes[0,0].legend(frameon=False)
    fig.supxlabel('Training prediction bin, low to high · Record count on the second line',fontsize=10)
    save_plot(fig,directory,3)


def money(value):
    return ('−$' if value<0 else '$')+f'{abs(value):,.2f}'


def format_value(x,fmt):
    if pd.isna(x):return '—'
    if fmt=='$':return money(x)
    if fmt=='m':return f'{x/1e6:,.2f}'
    if fmt=='%':return f'{100*x:,.2f}%'
    if fmt=='n':return f'{int(x):,}'
    if fmt=='s':return f'{x:.4g}'
    if fmt=='3':return f'{x:.3f}'
    return str(x)


def table(data,cols):
    frame=pd.DataFrame({name:data[field].map(lambda v:format_value(v,fmt)) for field,name,fmt in cols})
    return frame.to_markdown(index=False,disable_numparse=True)


def ref_table(df):
    return table(df, [('model','Model',''),('rmse','RMSE','$'),('mae','MAE','$'),('r2','R²','3'),('bias','Mean signed error','$'),
                      ('aggregate_ratio','Pred./obs.','3'),('predicted_total','Predicted ($M)','m'),('observed_total','Observed ($M)','m')])


def write_html(out,text):
    import bs4
    soup=bs4.BeautifulSoup(markdown.markdown(text,extensions=['tables','fenced_code']), 'html.parser')
    for img in soup.select('img[src]'):
        img['src']='data:image/png;base64,'+base64.b64encode((out/img['src']).read_bytes()).decode('ascii')
    for tab in soup.select('table'):
        tab.wrap(soup.new_tag('div',attrs={'class':'table-scroll','tabindex':'0'}))
    style="""*{box-sizing:border-box} body{font:17px/1.6 Georgia,serif;overflow-wrap:anywhere;color:#1b303c;background:#f5f7f6;margin:0} main{max-width:1140px;margin:auto;background:white;padding:48px clamp(18px,5vw,65px) 70px} h1,h2,h3{font-family:system-ui,sans-serif;line-height:1.23}h1{font-size:2.25rem} h2{font-size:1.48rem;margin-top:2.2rem;border-top:1px solid #c6d1d2;padding-top:1rem} h3{font-size:1.1rem} a{color:#00645e;overflow-wrap:anywhere} img{display:block;max-width:100%;height:auto;margin:1.5rem auto .2rem} table{font:13.5px/1.48 system-ui,sans-serif;white-space:nowrap;border-collapse:collapse;width:100%}.table-scroll{overflow:auto;margin:1.1rem 0} th{white-space:normal;overflow-wrap:normal} th,td{padding:7px 10px;border-bottom:1px solid #d6e1e1;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#e4eeeb}em{color:#435866}code{overflow-wrap:anywhere} @media print{main{padding:0}h2,h3{break-after:avoid}.table-scroll{overflow:visible}img,tr{break-inside:avoid}table{font-size:8px}th,td{padding:3px}}"""
    (out/'section_4_neural_model.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Florida NFIP · Section 4</title><style>'+style+'</style></head><body><main>'+str(soup)+'</main></body></html>',encoding='utf-8')


def fig(n,caption):
    return f'![{FIGURE_LABELS[n-1]}](figures/{FIGURES[n-1]})\n\n*Figure {n}. {caption}*'


def subgroup_table(sub,field):
    data=sub[sub.field.eq(field)].copy()
    wide=data.pivot(index=['split','group','n','sparse'],columns='model',values=['rmse','bias']).reset_index()
    cols=['Period','Loss year' if field=='loss_year' else 'Occupancy group','Records']
    rows=[]
    for _,s in wide.iterrows():
        label=str(s['group'].iloc[0]).replace('__','').replace('_',' ').strip().title()
        n=int(s['n'].iloc[0])
        row=[s['split'].iloc[0],label,f'{n:,}'+(' *' if n<30 else '')]
        for m in MODELS:
            row.extend([money(s['rmse',m]),money(s['bias',m])])
        rows.append(row)
    for m in MODELS:
        cols.extend([m+' RMSE',m+' bias'])
    return pd.DataFrame(rows,columns=cols).sort_values(['Period',cols[1]],key=lambda x: x.map({'validation':0,'test':1}) if x.name=='Period' else x).to_markdown(index=False,disable_numparse=True)


def band_table(band):
    b=band.copy()
    b['under']=b.apply(lambda r:f"{int(r.underpredicted_n):,} ({r.underpredicted_fraction:.1%})" if r.band==BANDS[-1] else '—',axis=1)
    return table(b,[('model','Model',''),('band','Observed band',''),('n','Records','n'),
                    ('observed_total','Observed ($M)','m'),('predicted_total','Predicted ($M)','m'),
                    ('signed_total_error','Signed total ($M)','m'),('bias','Mean signed error','$'),
                    ('sse_share','SSE share','%'),('under','P99 underpredicted','')])


def gain_line(ref,net):
    diff=ref-net
    return f'{money(diff)} ({diff/ref:+.2%})'


def contribution_text(paired):
    sentences=[]
    for split in PERIODS:
        rows=paired[paired.split.eq(split)].set_index('band')
        gains=rows.gamma_minus_mlp_sse
        magnitude=gains.abs().idxmax()
        val=gains.at[magnitude]/1e9
        total=gains.sum()/1e9
        direction='favored the MLP' if val>0 else 'favored Gamma' if val<0 else 'was zero'
        sentences.append(f"In {split}, the largest absolute contribution came from the {magnitude.lower()} band. Its signed contribution of {val:+,.2f} billion squared dollars {direction}. Across all three bands the difference was {total:+,.2f} billion squared dollars.")
    return ' '.join(sentences)


def groups_text(sub):
    years=sub[(sub.split=='test')&(sub.field=='loss_year')].pivot(index='group',columns='model',values='rmse')
    delta=years.Gamma-years.MLP
    occ=sub[(sub.split=='test')&(sub.field=='occupancy_group')&(sub.model=='MLP')].sort_values('n',ascending=False)
    main=occ.iloc[0]
    yr_counts=sub[(sub.split=='test') & (sub.field=='loss_year') & (sub.model=='MLP')].set_index('group').n
    modal_year=yr_counts.idxmax()
    mix=f"The {modal_year} loss year supplied {int(yr_counts.max()):,} of {COUNTS['test']:,} test claims ({yr_counts.max()/COUNTS['test']:.2%}), so cohort scores reflect that year disproportionately."
    small=sub[sub['sparse'] & sub.model.eq('MLP')]
    if small.empty:
        small_text="Every displayed group had at least 30 claims."
    else:
        labels=[f"{r.split} {str(r.group).replace('_',' ').strip().lower()} (n = {r.n:,})" for r in small.itertuples()]
        small_text="An asterisk marks sparse groups with fewer than 30 claims. The sparse groups were " + ', '.join(labels) + ". Their errors are sensitive to individual payments."
    return (f"The MLP achieved lower RMSE than Gamma in {int((delta>0).sum())} of {len(delta)} test years. The annual signed Gamma-minus-MLP difference ranged from {money(delta.min())} in {delta.idxmin()} to {money(delta.max())} in {delta.idxmax()}. "
            f"The largest test occupancy group, {str(main['group']).replace('_',' ').strip().lower()}, accounted for {main.n/COUNTS['test']:.1%} of claims. The pooled comparison therefore gives this group considerable weight. {mix} "
            + small_text)


def decision_text(test,cost):
    g,m,o=(test.loc[k] for k in ('Gamma','MLP','OLS'))
    winner=test.rmse.idxmin()
    diff=g.rmse-m.rmse
    if winner=='Gamma':
        first=f"Gamma is the preferred procedure for these later claims under the stated dollar-RMSE objective. Its test RMSE was {money(-diff)} lower than the network’s, so the added neural fitting effort did not buy an improvement on the primary criterion."
    elif winner=='MLP':
        first=f"The MLP is the preferred procedure for this cohort under the prespecified dollar-RMSE objective. Its advantage of {money(diff)} per claim ({diff/g.rmse:.2%}) over Gamma is the observed payoff for the additional fitting effort. Whether that error reduction pays for a recurring training pipeline depends on the value placed on prediction error."
    else:
        first=f"OLS is preferred for this cohort under the prespecified criterion. Its test RMSE was {money(g.rmse-o.rmse)} lower than Gamma’s and {money(m.rmse-o.rmse)} lower than the network’s."
    best_mae=test.mae.idxmin()
    first+=f" {best_mae} had the lowest test MAE, {money(test.at[best_mae,'mae'])}. Projected OLS had MAE of {money(o.mae)} and predicted {o.aggregate_ratio:.1%} of observed dollars. Its ranking on squared error therefore does not imply the best absolute or aggregate errors."
    return (first+f" The MLP had MAE of {money(m.mae)}. Its net signed error was {money(m.predicted_total-m.observed_total)} against Gamma’s {money(g.predicted_total-g.observed_total)}. "
            f"The MLP estimated {int(cost.at['MLP','parameter_count']):,} weights and biases and required {cost.at['MLP','family_search_seconds']:,.2f} seconds for its eight primary fits. Gamma used {int(cost.at['Gamma','parameter_count']):,} coefficients including its intercept and {cost.at['Gamma','family_search_seconds']:,.2f} seconds for its family search. "
            "Model form, regularization, optimization and encoding change together in this comparison. A performance difference cannot isolate the contribution of depth or a specific interaction.")


def author(out,benchmark,root,inputs):
    import os
    from urllib.parse import quote
    summary,band,paired,sub,cal,cost=inputs
    conf=get_json(out/'neural_config.json')
    w=get_json(out/'selected.json')
    replay=get_json(out/'validation_replay.json')
    grid=pd.DataFrame(get_json(out/'fit_results.json')).query('seed == 42').copy()
    grid['widths']=grid.hidden.map(lambda x:' × '.join(map(str,x)))
    seeds=pd.read_csv(out/'seed_sensitivity.csv')
    hist=pd.read_csv(out/'learning_history.csv')
    checkpoint=hist[(hist.candidate_id==w['candidate_id'])&(hist.seed==42)&(hist.epoch==w['best_epoch'])].iloc[0]
    last=hist[(hist.candidate_id==w['candidate_id'])&(hist.seed==42)].sort_values('epoch').iloc[-1]
    track=f"Across eligible grid fits, {int(grid.best_epoch.eq(1).sum())} of {int(grid.status.eq('eligible').sum())} recorded their lowest validation RMSE at the first evaluated epoch. At the end of the selected fit, training RMSE was {money(last.train_rmse)} and validation RMSE was {money(last.validation_rmse)}."
    if last.train_rmse<checkpoint.train_rmse and last.validation_rmse>checkpoint.validation_rmse:
        track+=" Continued optimization reduced in-period error while increasing error in the subsequent loss years."
    cv=summary[summary.split=='validation'].set_index('model')
    test=summary[summary.split=='test'].set_index('model')
    cutoff=get_json(benchmark/'results/tail_thresholds.json')
    hardware=get_json(benchmark/'verification/environment.json')['python_hardware']
    benchconf=get_json(benchmark/'benchmark_config.json')
    bdir=quote(os.path.relpath(benchmark,out),safe='/')
    release_dir=quote(os.path.relpath(root,out),safe='/')
    occupancy_counts=pd.read_csv(root/'tables/occupancy_codes_by_split.csv')
    codes=pd.to_numeric(occupancy_counts.raw_occupancy_code,errors='coerce')
    new_counts=occupancy_counts.loc[codes.between(11,19)].groupby('split').records.sum().reindex(['train','validation','test'],fill_value=0)
    allruns=grid.status.eq('eligible').all() and seeds.status.eq('eligible').all()
    status='All eight grid fits and both additional seed fits yielded eligible checkpoints.' if allruns else 'Failed fits and their recorded causes appear in the fit log. Only eligible checkpoints entered selection.'
    gt=table(grid,[('candidate_id','ID',''),('widths','Hidden widths',''),('dropout','Dropout',''),('learning_rate','Adam rate',''),
                   ('parameter_count','Parameters','n'),('best_epoch','Best epoch','n'),('epochs','Epochs run','n'),
                   ('best_validation_rmse','Validation RMSE','$'),('status','Status','')])
    st=table(seeds,[('seed','Seed','n'),('best_epoch','Best epoch','n'),('epochs','Epochs run','n'),
                    ('best_validation_rmse','Validation RMSE','$'),('fit_seconds','Fit seconds','s'),('status','Status','')])
    ready=seeds.best_validation_rmse.dropna()
    span=ready.max()-ready.min()
    gt99=band[(band.split=='test')&(band.band==BANDS[-1])].set_index('model')
    vt99=band[(band.split=='validation')&(band.band==BANDS[-1])].set_index('model')
    tstbelow=band[(band.split=='test')&(band.band==BANDS[0])].set_index('model')
    range_text=f'Eligible seed runs spanned {money(ready.min())} to {money(ready.max())}, a range of {money(span)}.'
    ranking=grid[grid.status.eq('eligible')].sort_values(['best_validation_rmse','parameter_count','candidate_id'])
    if len(ranking)>1:
        runner=ranking.iloc[1]
        margin=runner.best_validation_rmse-w['best_validation_rmse']
        comparison='smaller than' if margin<span else 'larger than' if margin>span else 'equal to'
        range_text+=f" The seed-42 margin over runner-up {runner.candidate_id} was {money(margin)}, {comparison} the {money(span)} range from changing the selected configuration’s seed. These three runs provide no sampling interval for the architecture difference."
    raw_text=' '.join(f"{s.capitalize()} had {int(summary.set_index(['split','model']).at[(s,'MLP'),'negative_raw_n']):,} negative raw neural predictions ({summary.set_index(['split','model']).at[(s,'MLP'),'negative_raw_fraction']:.2%})." for s in PERIODS)
    summary_cols=['model','rmse','mae','r2','bias','aggregate_ratio','predicted_total','observed_total']
    g,m,o=(test.loc[k] for k in ('Gamma','MLP','OLS'))
    cost_table=table(cost.reset_index(),[('model','Model',''),('parameter_count','Parameters','n'),('training_seconds','Selected fit (s)','s'),('family_search_seconds','Family search (s)','s'),('extra_seed_check_seconds','Extra seeds (s)','s'),('prediction_seconds','Test prediction (s)','s')])
    ptab=paired.assign(sse_billion=paired.gamma_minus_mlp_sse/1e9,mse_million=paired.contribution_to_mse_change/1e6)
    contribution=table(ptab,[('split','Period',''),('band','Observed band',''),('n','Records','n'),('sse_billion','ΔSSE ($² billions)','3'),('mse_million','ΔSSE / period n ($² millions)','3')])
    peak=cal[(cal.split=='test')&cal.n.gt(0)].groupby('model',as_index=False).tail(1).copy()
    peak['gap']=peak.predicted_mean-peak.observed_mean
    peak_table=table(peak,[('model','Model',''),('bin','Highest occupied bin','n'),('n','Records','n'),('predicted_mean','Predicted mean','$'),('observed_mean','Observed mean','$'),('gap','Mean signed error','$')])
    peak_rows=peak.set_index('model')
    high_bin_text=' '.join(f"In its highest occupied test bin, {model} {'overpredicted' if peak_rows.at[model,'gap']>0 else 'underpredicted'} mean payment by {money(abs(peak_rows.at[model,'gap']))}." for model in ['Gamma','MLP'])
    verdict=decision_text(test,cost)
    highest=gt99.loc['MLP']
    if (test.aggregate_ratio<1).all():
        closest=test.aggregate_ratio.idxmax()
        aggregate_text=f"All three models underpredicted the total of {money(m.observed_total)}. They predicted between {test.aggregate_ratio.min():.2%} and {test.aggregate_ratio.max():.2%} of observed dollars. {closest} had the smallest aggregate shortfall, {money(test.at[closest,'observed_total']-test.at[closest,'predicted_total'])}."
    else:
        aggregate_text=f"The aggregate predicted/observed ratio ranged from {test.aggregate_ratio.min():.3f} to {test.aggregate_ratio.max():.3f}."
    vshare=vt99.at['MLP','n']/COUNTS['validation']
    tshare=highest.n/COUNTS['test']
    tailshift=f"Claims at or above the fixed P99 threshold made up {vshare:.2%} of validation and {tshare:.2%} of test records."
    test_parts=paired[paired.split.eq('test')].set_index('band').gamma_minus_mlp_sse
    if test_parts[BANDS[1]]>0 and -test_parts[BANDS[2]]>test_parts[BANDS[1]]:
        tailshift+=f" The MLP improved on Gamma in the P90–P99 band by {test_parts[BANDS[1]]/1e12:,.2f} trillion squared dollars. The top band more than erased that gain, adding {-test_parts[BANDS[2]]/1e12:,.2f} trillion squared dollars of neural error relative to Gamma."

    text=f"""# Section 4. Deep learning for Florida NFIP claim severity

## 4(a). Architecture and rationale

The prediction target is the expected positive, observed building payment for one Florida NFIP claim record, in constant 2025 US dollars. The network estimates a conditional mean using building age, inflation-adjusted coverage, corrected occupancy group, rated flood zone, county, FEMA floor/building-type category, elevation indicator, basement or enclosure type, and post-FIRM construction status as its nine predictors. The extract measures payments recorded at extraction. Ultimate settlement may differ. Restriction to positive payments defines a severity analysis. Missing building payments and observed zeros have distinct administrative meanings and both fall outside this estimand.

A multilayer perceptron (MLP) maps 115 encoded inputs through two fully connected ReLU layers, applies dropout after each hidden activation, and returns one linear output. The narrow candidate uses 10 units in each layer, following cells 19–22 of the course notebook *Training_a_Deep_Neural_Network_with_Time_Series_Data_final.ipynb*. The 64- and 32-unit alternative allows the association between coverage and average payment to vary with other characteristics such as occupancy. Validation tests whether the added flexibility improves prediction. Each input describes one claim. The experiment adapts the course architecture to one vector per claim and uses Adam in place of the notebook’s SGD with momentum.

Projected OLS supplies the course baseline. The log-link Gamma GLM with regularization α = 1 was Section 3’s best conventional procedure by validation RMSE among 21 configurations. Gamma supplies the principal test of incremental accuracy over an actuarial severity model. The audited Section 2 review provides the severity-modeling context. [Section 2 review]({bdir}/verification/audited_section2.md) · [Section 3 handoff]({bdir}/section_4_handoff.md)

## 4(b). Temporal split and shared predictors

| Role | Loss years | Claim records | Neural columns | Classical columns |
|---|---|---:|---:|---:|
| Fit weights and preprocessing | 2000–2018 | 98,832 | 115 | 108 |
| Select and stop | 2019–2020 | 7,805 | 115 | 108 |
| Final paired evaluation | 2021–2023 | 46,414 | 115 | 108 |

The chronological split asks how a procedure built on earlier losses performs on later ones. The nine source variables are shared across models. The released inputs retain the training-fitted scaling, category vocabulary and column order. The project maps FEMA’s documented occupancy definitions into common residential and nonresidential groups across coding eras. Among retained claims, codes 11–19 occurred on {new_counts['train']:,} training, {new_counts['validation']:,} validation and {new_counts['test']:,} test records ({new_counts['test']/COUNTS['test']:.2%} of test claims). This coding shift makes the common grouping important for interpreting the later period. [Occupancy crosswalk]({release_dir}/tables/occupancy_code_crosswalk.csv) · [Released split counts]({release_dir}/tables/occupancy_codes_by_split.csv)

Unseen categorical states follow the frozen all-zero block rule, while separate diagnostics retain their status. The classical design uses reference coding. Claim ID aligns records, and loss year supports diagnostics. Neither is an input to the estimators. [Schema and original benchmark freeze]({bdir}/benchmark_freeze.json)

Development used the first two periods. Before fitting the network, the original Section 3 wrappers reproduced validation RMSE and MAE of {money(cv.at['OLS','rmse'])} and {money(cv.at['OLS','mae'])} for OLS and {money(cv.at['Gamma','rmse'])} and {money(cv.at['Gamma','mae'])} for Gamma. Gamma’s projected predictions exceeded actual validation dollars by {cv.at['Gamma','aggregate_ratio']-1:.2%}, yet it underpredicted {int(vt99.at['Gamma','underpredicted_n'])} of {int(vt99.at['Gamma','n'])} claims above or at the training P99. These extremes contributed {vt99.at['Gamma','sse_share']:.2%} of Gamma’s validation squared error. [Release and validation replay](preflight.json)

## 4(c). Training, validation and checkpoint selection

Let *s* be the mean positive payment in the training period. Here *s* = {w['target_scale']:.12f} dollars. Adam minimized the ordinary, unweighted mean of (yᵢ/s − f(xᵢ))². Multiplying this loss by s² gives unprojected dollar MSE at the same predictions. Each linear network output was converted to a raw dollar prediction s f(xᵢ). Evaluation used max(0, s f(xᵢ)), matching the conventional scoring rule. Projection changes the evaluation loss whenever a raw prediction is negative. Both raw and scored values were retained. {raw_text}

The prespecified grid crossed widths, dropout and two fixed Adam rates. Weight decay was zero. Each fit initialized new weights and optimizer state and shuffled the training order each epoch. All 98,832 claims contributed once, including the final 16-record minibatch after 386 full batches of 256. Validation retained its released order. Python, NumPy, the PyTorch initializer and dropout generator, and a separate training-shuffle generator used the fit seed. The run used {conf['framework']} {conf['framework_version']} on a CPU with {conf['torch_threads']} intra-op and {conf['torch_interop_threads']} inter-op thread. Inputs and weights were {conf['parameter_dtype']}. Dollar metrics accumulated in {conf['metrics_dtype']}. Week 2 part 2 (regularization, slides 2–5, 10–13 and 15) motivates a separate validation period, dropout and early stopping. Week 3 optimization (slides 2–3) and part 2 (slides 2–3, 12–13) motivate fixed input scaling, minibatches and Adam. [Pre-fit settings and seed policy](neural_config.json)

Each epoch ended with full inference-mode passes on training and validation, with dropout disabled. A strict decrease in unrounded projected validation RMSE saved the checkpoint. Exact epoch ties kept the earlier epoch. Training stopped after 12 epochs without improvement or at epoch 150. Across eligible seed-42 checkpoints the decision rule minimized unrounded validation RMSE, then parameter count, then configuration ID. {status}

{gt}

The selected configuration was **{w['candidate_id']}**, with hidden widths {' and '.join(map(str,w['hidden']))}, dropout {w['dropout']:.2f}, learning rate {w['learning_rate']:.4f}, and {w['parameter_count']:,} trainable parameters. Its best checkpoint came at epoch {w['best_epoch']} of {w['epochs']} completed. At that epoch projected training RMSE was {money(checkpoint.train_rmse)} and projected validation RMSE was {money(checkpoint.validation_rmse)}. The epoch’s averaged minibatch training loss was {checkpoint.training_scaled_mse:.5f} in squared normalized units. {track} Figure 1 compares train and validation with the same inference-mode scoring rule. [Epoch metrics](learning_history.csv) · [All fit outcomes](fit_results.json)

{fig(1,'Each gray line is one alternative seed-42 configuration. The selected network is highlighted. The dashed vertical line marks its lowest unrounded validation RMSE.')}

{st}

{range_text} Three runs describe sensitivity to initialization and training order on these validation claims. Only the prespecified seed-42 checkpoint entered final scoring, with weights from the original training period. A fresh process reloaded it and verified raw and projected validation predictions across {replay['n']:,} claims. The maximum absolute raw difference was {replay['max_abs_difference_usd']:.4g} dollars, against absolute tolerance {replay['atol_dollars']:.2g} dollars plus relative tolerance {replay['rtol']:.2g}. Before test scoring, the freeze bound the checkpoint to the schema, scale, projection, ordered identities, diagnostics, benchmark models and scoring implementation. [Seed sensitivity](seed_sensitivity.csv) · [Checkpoint replay](validation_replay.json) · [Neural freeze](neural_freeze.json)

## 4(d). Benchmark comparison and justification of complexity

All three frozen procedures scored the same 46,414 test records in one joint comparison. The paired rows preserve observed payment and raw and projected predictions under each unique ID. Table calculations below use the saved comparison. Each row receives equal weight. Mean signed error is prediction minus observation. Predicted/observed is the ratio of dollar totals. R² uses variation around the observed mean of the relevant period. [Joint evaluation receipt](final/comparison_receipt.json) · [Alignment and file identities](final/paired_receipt.json)

### Validation results · 2019–2020

{ref_table(cv.reset_index()[summary_cols])}

Validation served model selection. These scores motivated the frozen choice and can be optimistic for that procedure. [Validation comparison, full precision](results/validation_comparison.csv)

### Test results · 2021–2023

{ref_table(test.reset_index()[summary_cols])}

The MLP’s signed improvement in test RMSE was **{gain_line(g.rmse,m.rmse)} relative to Gamma** and **{gain_line(o.rmse,m.rmse)} relative to OLS**. Each difference subtracts MLP RMSE from that comparator’s RMSE. The percentage uses that comparator’s own test RMSE as denominator. A negative result means the MLP had higher error. {aggregate_text} [Test comparison, full precision](results/test_comparison.csv) · [Paired test predictions](final/paired_test.parquet)

{fig(2,'RMSE gives relatively greater weight to large misses. MAE gives each dollar of absolute error the same weight. The two panels use a common vertical scale.')}

### Aggregate and large-claim errors

The P90 and P99 thresholds were {money(cutoff['p90'])} and {money(cutoff['p99'])}, respectively, from the training payment distribution. The analysis uses full-precision thresholds in both periods. The first band ends immediately below P90. The second includes P90 and excludes P99. The final band includes P99 and above. These retrospective bands rely on realized severity and cannot identify extreme claims when scoring a new record. SSE share is each band’s sum of squared residuals divided by the same model’s period SSE. Dollar totals are in millions of constant 2025 dollars and rounded only for display. [Training thresholds]({bdir}/results/tail_thresholds.json)

**Validation bands**

{band_table(band[band.split=='validation'])}

**Test bands**

{band_table(band[band.split=='test'])}

For the frozen MLP, test claims below training P90 contributed a signed {money(tstbelow.at['MLP','signed_total_error'])}, and claims at or above training P99 contributed {money(highest.signed_total_error)}. The three signed totals reconcile to the whole-cohort error of {money(m.predicted_total-m.observed_total)}. Among the {int(highest.n):,} extreme test claims the MLP underpredicted {int(highest.underpredicted_n):,} ({highest.underpredicted_fraction:.2%}) and Gamma underpredicted {int(gt99.at['Gamma','underpredicted_n']):,} ({gt99.at['Gamma','underpredicted_fraction']:.2%}). These extremes accounted for {highest.sse_share:.2%} of MLP test SSE and {gt99.at['Gamma','sse_share']:.2%} of Gamma test SSE. Aggregate totals can conceal offsetting signed errors among severity bands. [All severity diagnostics](results/band_diagnostics.csv)

{contribution}

Each row sums Gamma squared error minus MLP squared error on exactly the same claims. A positive entry favors the MLP. Dividing by the entire period’s record count gives additive contributions to the MSE difference. {contribution_text(paired)} {tailshift} [Full-precision paired contributions](results/paired_band_contributions.csv)

{fig(3,'Bars to the right indicate lower squared error for the MLP. Bars to the left indicate lower squared error for Gamma. Each panel’s three signed bars sum to its overall MSE difference.')}

### Calibration and changing conditions

Each model’s training predictions define up to ten ascending risk bins using empirical quantiles. Duplicate cuts collapse and ties enter one bin. Frozen boundaries with open-ended extremes assign validation and test claims without recalculating quantiles. OLS and Gamma reuse the Section 3 boundaries. MLP uses the identical algorithm on its frozen training predictions. As the risk score and cutpoints differ by model, the kth bin can contain different claim IDs across models. Each observed/predicted pair within a bin uses the same records. Counts under the ticks show the composition of each period.

{fig(4,'Observed and predicted mean payments in the same model-specific bin. The shared vertical scale permits dollar comparisons across panels. The highest occupied test bins are quantified below.')}

{peak_table}

{high_bin_text} These groups are defined by predicted risk. The P99 comparison selects by observed payment and answers a different question. [All calibration intervals, counts and means](results/calibration.csv)

**Paired results by loss year**

{subgroup_table(sub,'loss_year')}

**Paired results by corrected occupancy group**

{subgroup_table(sub,'occupancy_group')}

{groups_text(sub)} Storm mix, geography and claims administration can change across periods. Public claim IDs cannot establish property-level independence across events, and the retrospective extract does not establish predictor availability at first notification. Subgroup and tail differences are descriptive. [Full subgroup scores and denominators](results/subgroups.csv)

### Does the test gain warrant the added complexity?

{cost_table}

Timings are elapsed seconds on the same {hardware.get('machdep.cpu.brand_string',hardware.get('machine','CPU'))} host. The neural run used {conf['torch_threads']} PyTorch compute thread. Section 3 recorded a {benchconf['threads']}-thread setting for conventional fitting. A selected fit is included in its family’s search time. Neural search covers eight fits, and the extra-seed time covers two additional fits. Each test inference used one CPU thread and covered the common cohort. The OLS and Gamma timers cover their wrappers’ raw predictions. MLP timing includes batched forward passes and conversion to raw dollars. File loading and report generation are outside these prediction timings. Timing includes implementation-specific overhead and depends on library and thread settings. [Measured complexity](results/complexity.csv)

{verdict}

[Executed analysis notebook](section_4_neural_model.ipynb) · [Saved neural checkpoint](winner.pt) · [Final joint scores](final/final_scores.csv)
"""
    return text,verdict


def notebook(out,verdict):
    md=nbformat.v4.new_markdown_cell
    code=nbformat.v4.new_code_cell
    cells=[
        md("# Section 4 · Florida NFIP claim severity\n\nThis executed companion uses the frozen selection records and the saved joint evaluation. Run the cells in order from the directory containing this notebook. Dollar figures refer to positive observed building payments in constant 2025 US dollars."),
        code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display

run = Path.cwd()
def config(name):
    return json.loads((run / name).read_text())
def results(name):
    return pd.read_csv(run / 'results' / (name + '.csv'), float_precision='round_trip')
def figure(name):
    display(Image(filename=str(run / 'figures' / name)))

settings = config('neural_config.json')
winner = config('selected.json')
freeze = config('neural_freeze.json')
receipt = config('final/comparison_receipt.json')
assert receipt['status'] == 'complete'
assert winner['seed'] == 42
pd.Series({k: settings[k] for k in ['framework','framework_version','device','weight_decay','batch_size','patience','n_epochs_max']})"""),
        md("## 4(a). Architecture and rationale\n\nThe course example supplies two dense ReLU layers and a linear output. The two widths below test capacity on a claim-level vector. Dropout acts after each hidden layer. The conditional-mean target is a positive observed building payment."),
        code("""grid = pd.DataFrame(config('fit_results.json'))
search = grid.query("seed == 42").copy()
assert len(search) == 8 and search.candidate_id.is_unique
display(search[['candidate_id','hidden','dropout','learning_rate','parameter_count','status']])
print('Selected widths:', winner['hidden'], '    Training-mean target scale (USD):', winner['target_scale'])"""),
        md("## 4(b). Temporal split\n\nFitting used 98,832 claims from 2000–2018. Validation used 2019–2020. The reserved test spans 2021–2023. Each model uses the same nine source predictors, encoded into 115 neural or 108 classical columns."),
        code("""paired = {'validation': pd.read_parquet(run / 'validation_paired.parquet'),
          'test': pd.read_parquet(run / 'final' / 'paired_test.parquet')}
assert not set(paired['validation'].id) & set(paired['test'].id)
for period, claims in paired.items():
    assert claims.id.is_unique and claims['split'].eq(period).all()
    print(period, len(claims), 'claims, years', sorted(claims.loss_year.unique().tolist()))
pd.DataFrame(config('preflight.json')['benchmark_validation_replay']).T[['n','rmse','mae']]"""),
        md("## 4(c). Training and selection\n\nCompare checkpoints using projected validation dollar RMSE. Each eligible configuration supplies its best epoch for seed 42. Two runs with different seeds assess variation after choosing the configuration."),
        code("""eligible = search.query("status == 'eligible'")
best = eligible.sort_values(['best_validation_rmse','parameter_count','candidate_id']).iloc[0]
assert best.candidate_id == winner['candidate_id'] and best.best_epoch == winner['best_epoch']
display(search[['candidate_id','epochs','best_epoch','best_validation_rmse','fit_seconds']])
seeds = pd.read_csv(run / 'seed_sensitivity.csv')
display(seeds[['seed','best_epoch','best_validation_rmse','status']])
s = seeds.best_validation_rmse.dropna()
print('Seed range in dollars:', round(s.max() - s.min(), 2))
figure('01_learning.png')"""),
        md("## 4(d). Benchmark comparison and complexity\n\nRecompute each model’s aggregate scores directly from the saved aligned records and reconcile them to the report. A positive bias denotes overprediction."),
        code("""for split, claims in paired.items():
    summary = results(split + '_comparison').set_index('model')
    y = claims.observed.to_numpy()
    for model in ['OLS','Gamma','MLP']:
        pred = claims[model].to_numpy()
        np.testing.assert_array_equal(pred, np.maximum(0., claims[model + '_raw']))
        err = pred - y
        measures = [np.sqrt(np.mean(err**2)), np.mean(abs(err)), 1 - np.sum(err**2) / np.sum((y-y.mean())**2),
                    err.mean(), pred.sum() / y.sum(), pred.sum(), y.sum()]
        keys = ['rmse','mae','r2','bias','aggregate_ratio','predicted_total','observed_total']
        np.testing.assert_allclose(measures, summary.loc[model,keys].to_numpy(float), rtol=1e-11, atol=1e-5)
    print(split.capitalize())
    display(summary[['n'] + keys])
figure('02_errors.png')"""),
        md("### Outcome-defined severity and paired squared error\n\nUse the frozen training P90 and P99 values in both periods. Each claim enters exactly one band. A positive Gamma-minus-MLP SSE difference favors the network. Dividing each band contribution by the cohort count gives additive MSE contributions."),
        code("""bands = results('band_diagnostics')
parts = results('paired_band_contributions')
cuts = [freeze['tail_thresholds'][k] for k in ('p90','p99')]
for split, claims in paired.items():
    y = claims.observed.to_numpy()
    assign = np.searchsorted(cuts, y, side='right')
    diff = (y-claims.Gamma.to_numpy())**2 - (y-claims.MLP.to_numpy())**2
    contributions = parts.loc[parts.split.eq(split)].set_index('band')
    labels = ['Below P90','P90 to below P99','P99 and above']
    expected = [diff[assign == i].sum() for i in range(3)]
    np.testing.assert_allclose(expected, contributions.loc[labels,'gamma_minus_mlp_sse'], rtol=1e-10, atol=.05)
    np.testing.assert_allclose(sum(expected), diff.sum(), rtol=1e-10, atol=.05)
    for model in ['OLS','Gamma','MLP']:
        band = bands[bands.split.eq(split) & bands.model.eq(model)]
        np.testing.assert_allclose(band.signed_total_error.sum(), (claims[model] - y).sum(), rtol=1e-11, atol=1e-5)
display(bands[['split','model','band','n','observed_total','predicted_total','bias','sse_share','underpredicted_n','underpredicted_fraction']])
display(parts)
figure('03_tail_contributions.png')"""),
        md("### Calibration, changing conditions and cost\n\nEach model uses its frozen training risk bins. Calibration counts appear below each tick. Sparse subgroups have fewer than 30 records. The timing table separates selected fits, the family search, seed sensitivity and final prediction."),
        code("""cal = results('calibration')
subgroups = results('subgroups')
for (split,model), bins in cal.groupby(['split','model']):
    assert bins.n.sum() == len(paired[split])
    y_total = np.nansum(bins.n * bins.observed_mean)
    np.testing.assert_allclose(y_total, paired[split].observed.sum(), rtol=1e-11)
display(subgroups[['split','field','group','model','n','rmse','bias','sparse']])
figure('04_calibration.png')
display(results('complexity'))"""),
        md(verdict),
    ]
    doc=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    client=NotebookClient(doc,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(out)}})
    client.execute()
    nbformat.validate(doc)
    if not all(c.execution_count and c.outputs for c in doc.cells if c.cell_type=='code'):
        raise ValueError('Notebook execution did not populate every analysis cell')
    embedded=[base64.b64decode(output.get('data',{}).get('image/png',''))
              for c in doc.cells if c.cell_type=='code' for output in c.outputs if 'image/png' in output.get('data',{})]
    if embedded != [(out/'figures'/name).read_bytes() for name in FIGURES]:
        raise ValueError('Executed notebook figures differ from saved PNG files')
    nbformat.write(doc,out/'section_4_neural_model.ipynb')


def build(out,benchmark,root):
    out,benchmark,root=(Path(p).resolve() for p in (out,benchmark,root))
    import hashlib
    manifest=root/'artifacts/preprocessing_manifest.json'
    expected=get_json(out/'neural_config.json')['preprocessing_manifest_sha256']
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=expected:
        raise ValueError('Supplied release preprocessing manifest differs from the fitting record')
    values=collect(out,benchmark)
    summary,_,paired,_,cal,_=values
    history=pd.read_csv(out/'learning_history.csv',float_precision='round_trip')
    make_figures(out,summary,paired,cal,history,get_json(out/'selected.json'))
    body,verdict=author(out,benchmark,root,values)
    (out/'section_4_neural_model.md').write_text(body,encoding='utf-8')
    write_html(out,body)
    notebook(out,verdict)
    return out/'section_4_neural_model.html'
