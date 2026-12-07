"""Plot two reconciled views of the portfolio error using the diagnosis tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def draw():
    storms=pd.read_csv(ROOT/'diagnosis/by_storm.csv').set_index('storm_name').net_gap/1e9
    bands=pd.read_csv(ROOT/'diagnosis/payment_bands.csv').set_index('payment_band').net_gap/1e9
    named=['Helene','Ian','Milton','Idalia']
    left=storms.loc[named].tolist()+[storms.drop(named).sum()]
    right=bands.tolist()
    assert np.isclose(sum(left),sum(right)) and sum(left)>6
    fig,axes=plt.subplots(ncols=2,figsize=(11.2,4.25))
    fig.subplots_adjust(left=.13,right=.975,bottom=.2,top=.82,wspace=.6)
    for ax,labels,values,title in zip(axes,
            [named+['Other 8 storms'],['Below P50','P50–P90','P90–P99','P99–P99.9','P99.9 and up']],
            [left,right],['By named storm','By observed payment band']):
        y=np.arange(len(values))
        ax.barh(y,values,color=['#146454' if v>=0 else '#aa542e' for v in values],height=.61)
        ax.set_yticks(y,labels,fontsize=10)
        ax.set_ylim(4.65,-.65)
        ax.set_xlim(-1.6,4.1)
        ax.axvline(0,color='#46544f',linewidth=.9)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.grid(axis='x',color='#d9dedb',linewidth=.7); ax.set_axisbelow(True)
        ax.set_xlabel('Observed minus predicted ($ billions)',fontsize=10)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(axis='both',length=0,pad=5)
        for j,v in enumerate(values):
            ax.text(v+.065,j,f'{v:+.2f}'.replace('-','−'),ha='left',va='center',fontsize=10,color='#192d28' if v>=0 else 'white')
        ax.set_title(title,loc='left',fontsize=14,fontweight='bold',pad=10)
    fig.suptitle('Where the $6.56 billion shortfall arose',x=.03,ha='left',fontsize=17,fontweight='bold',color='#16392f')
    fig.text(.03,.03,'Each panel reconciles to the same portfolio total. Payment percentile boundaries come from the four training storms.',fontsize=9,color='#384c43')
    fig.savefig(ROOT/'gap_contributions.png',dpi=175,bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':draw()
