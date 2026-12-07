"""Draw the comparison using the six fresh-test operating points."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = ["logistic","spatial","cnn"]
NAMES = ["Logistic\nregression","Spatial\nboosting","CNN"]


def render(results, tiles, floods, target, output):
    panels = [
        ("Flood recall", "Average across floods", lambda x:x["equal_event_recall"]),
        ("Flood overlap (IoU)", "Average across floods", lambda x:x["equal_event_iou"]),
        ("Land incorrectly flagged", "Share of all labeled land cells", lambda x:x["pooled"]["land_fpr"]),
        ("Permanent water incorrectly flagged", "Share of all labeled permanent-water cells", lambda x:x["pooled"]["permanent_water_fpr"]),
    ]
    fig, axes = plt.subplots(2,2,figsize=(10,7),dpi=165)
    fig.subplots_adjust(left=.10,right=.98,top=.80,bottom=.16,hspace=.66,wspace=.26)
    fig.text(.10,.951,"What happened at the frozen recall cutoffs?",fontsize=20,weight="bold",color="#17242c")
    fig.text(.10,.901,f"{floods} newly held-out Kuro Siwo floods  ·  {tiles} sampled tiles  ·  {target:.0%} validation recall target",fontsize=10,color="#50616c")
    for panel,(ax,(title,unit,extract)) in enumerate(zip(axes.flat,panels,strict=True)):
        ax.set_title(title,loc="left",weight="bold",fontsize=11,pad=12)
        ax.text(0,1.02,unit,transform=ax.transAxes,fontsize=8.5,color="#53616a")
        x = np.arange(len(FAMILIES))
        for offset,mode,label,color in ((-.17,"post","After only","#9eb5c1"),(.17,"paired","Before and after","#12618f")):
            values = [extract(results[f"{family}_{mode}"]) for family in FAMILIES]
            bars = ax.bar(x+offset,[0 if v is None else 100*v for v in values],width=.30,color=color,label=label)
            ax.bar_label(bars,labels=["—" if v is None else f"{v:.1%}" for v in values],fontsize=8,padding=3)
        if panel == 0:
            ax.axhline(target*100,color="#A04B33",linestyle="--",linewidth=1)
        ax.set_xticks(x,NAMES,fontsize=8)
        ax.set_ylabel("Percent")
        ax.set_ylim(0,109)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y",color="#e0e8ed")
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc="lower center",bbox_to_anchor=(.53,.045),ncol=2)
    fig.savefig(output,facecolor="white")
    plt.close(fig)
