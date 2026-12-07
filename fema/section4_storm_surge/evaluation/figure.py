"""Visualize gate coverage and forecast error across the twelve test storms."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def main():
    records=pd.read_csv(HERE/'by_storm.csv').query("arm=='full'")
    support=pd.read_csv(HERE.parent/'inputs/coverage.csv').query("split=='test'")
    rows=support.merge(records[['panel','delta_claim_rmse']],left_on='storm_name',right_on='panel',validate='one_to_one')
    rows=rows.assign(year=rows.storm.str[-4:],sequence=rows.storm.str[2:4]).sort_values(['year','sequence'])
    y=np.arange(len(rows))
    fig,ax=plt.subplots(ncols=2,sharey=True,figsize=(9.8,5.6))
    fig.subplots_adjust(left=.19,right=.98,wspace=.19,bottom=.13,top=.87)
    ax[0].barh(y,100*rows.triggered/rows.n,height=.52,color='#356e81')
    ax[0].set_xlim(0,100);ax[0].set_xlabel('Share of claims (%)');ax[0].set_title('Forecast of 6 ft or more',loc='left')
    ax[0].set_yticks(y,[f'{r.storm_name}  {r.year}' for r in rows.itertuples()])
    delta=rows.delta_claim_rmse.to_numpy()/1000.
    ax[1].hlines(y,np.minimum(delta,0),np.maximum(delta,0),colors=np.where(delta<=0,'#116452','#ac5431'),linewidth=3)
    ax[1].scatter(delta,y,s=30,c=np.where(delta<=0,'#116452','#ac5431'),zorder=4)
    if np.all(delta==0):ax[1].set_xlim(-1,1)
    else:
        width=max(abs(delta).max(),.2);ax[1].set_xlim(min(0,delta.min())-.09*width,max(0,delta.max())+.09*width)
    ax[1].axvline(0,color='#445d56',lw=1)
    ax[1].set_title('Full surge rule minus hybrid',loc='left');ax[1].set_xlabel('Change in storm RMSE ($ thousands)')
    for a in ax:
        for spine in a.spines.values():spine.set_visible(False)
        a.set_axisbelow(True);a.grid(axis='x',color='#dbe1dd');a.tick_params(length=0,pad=5)
    ax[0].invert_yaxis();fig.suptitle('Where the surge rule changed forecasts',x=.06,ha='left',fontsize=17,fontweight='bold')
    fig.savefig(HERE/'storm_comparison.png',dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)
if __name__=='__main__':main()
