"""Render a labelled gallery outside the model input directory."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def read(path):
    with path.open() as stream: return list(csv.DictReader(stream))

def main():
    contexts={r['context_id']:r for r in read(ROOT/'context_keys.csv')}
    rows=[r for r in read(HERE/'index.csv') if r['admitted']=='True']
    for r in rows:
        with Image.open(ROOT/r['radar_path']) as im:
            ix=np.asarray(im)
        r['echo25']=np.mean(ix>=115)
        r['display']=np.ma.masked_where(ix==0,(ix.astype(np.float32)-65)/2)
    chosen=[]
    for split in ('train','validation'):
        group=sorted((r for r in rows if r['split']==split),key=lambda r:(r['echo25'],float(r['encoded_fraction']),r['context_id']))
        seen=set()
        for q in (.35,.90):
            k=round(q*(len(group)-1))
            nearest=sorted(range(len(group)),key=lambda i:abs(i-k))
            selected=next(group[i] for i in nearest if group[i]['weather_day'] not in seen)
            chosen.append(selected);seen.add(selected['weather_day'])
    fig=plt.figure(figsize=(9.2,6.7),layout='constrained',facecolor='white')
    axes=fig.subplots(2,2)
    cmap=plt.get_cmap('magma').copy();cmap.set_bad('#dbe3e8')
    for ax,r in zip(axes.flat,chosen,strict=True):
        im=ax.imshow(r['display'],cmap=cmap,vmin=-32,vmax=65,interpolation='nearest')
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(False)
        name=contexts[r['context_id']]['county_name']
        ax.set_title(f"{name} County  ·  {r['weather_day']}\n{r['split'].title()}  |  18:00 UTC",fontsize=10,loc='left')
    fig.suptitle('Florida radar reflectivity at county centers',fontsize=16,weight='bold')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Base reflectivity (dBZ)',shrink=.8,extend='max')
    fig.supxlabel('Each crop spans 0.64° per side. Pale gray indicates no encoded return or unavailable coverage.',fontsize=9)
    fig.savefig(HERE/'radar_examples.png',dpi=145)
    plt.close(fig)
    print([(r['context_id'],round(r['echo25'],4)) for r in chosen])

if __name__=='__main__':main()
