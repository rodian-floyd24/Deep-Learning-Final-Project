"""Check new scores and show how the unchanged event affects the earlier seven-storm comparison."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare import HERE, ROOT, release

sys.path.insert(0,str(ROOT/'section4_surge_gate/evaluation'))
from score import summarize

OLD=ROOT/'section4_surge_gate/evaluation/pairs.parquet'
READ=['id','storm','observed','baseline','six_foot','height_gate','claim_gate','surge_ft']


def main():
    prior=pd.read_parquet(OLD,columns=READ)
    new=pd.read_parquet(HERE/'pairs.parquet',columns=READ)
    assert prior.storm.nunique()==7 and len(prior)==91480
    assert new.storm.nunique()==1 and len(new)==625 and new.id.is_unique
    assert not set(prior.storm)&set(new.storm) and not new.id.isin(prior.id).any()
    combined=pd.concat([prior,new],ignore_index=True)
    rows=[]
    for scope,data in [
        ('Original seven storms',prior),
        ('New event only',new),
        ('Original seven and new event',combined),
    ]:
        rows.extend(summarize(data,scope))
    scores=pd.DataFrame(rows)
    for within in scores.groupby('scope',sort=False):
        _,g=within
        baseline_pred=g.iloc[0].predicted
        actual=g.iloc[0].observed
        assert np.allclose(g.gap,actual-g.predicted)
        assert np.allclose(g.gap_reduction,abs(actual-baseline_pred)-abs(g.gap))
    scores.to_csv(HERE/'combined_sensitivity.csv',index=False)
    event=scores.loc[scores.scope.eq('New event only')].iloc[0]
    pooled=scores.loc[scores.scope.eq('Original seven and new event')&scores.arm.eq('claim_gate')].iloc[0]
    metadata=json.loads((HERE/'feature_receipt.json').read_text())
    issue=json.loads((HERE/'issue.json').read_text())
    attribution=json.loads((HERE/'attribution_receipt.json').read_text())
    assert attribution['state_counts']=={'NC':metadata['all_positive']}
    report=f"""# Later whole-event holdout

The frozen no-rain hybrid predicted **${event.predicted:,.2f}** in building payments on **{int(event.n)}** eligible North Carolina claims attributed by FEMA to Potential Tropical Cyclone Eight. FEMA recorded **${event.observed:,.2f}** in payments, an overprediction of **${abs(event.gap):,.2f}**. Claim-weighted and storm-weighted RMSE were both **${event.claim_rmse:,.2f}** because this test contains one whole event. All amounts are in 2025 dollars.

The six-foot rule, nine-foot rule, and targeted claim rule all left predictions unchanged. Across the three intake cutoff dates, the basin-wide archived forecast procedure found **{issue['max_basin_upper_ft']:g} feet** as the largest verified upper bound on any segment. With no qualifying claim, the holdout tests the baseline and how the frozen adjustment behaves when its trigger is absent. It supplies zero cases for judging whether an increase improves predictions.

## Design and checks

- FEMA tagged {metadata['all_positive']} North Carolina records with positive building payments to this event in the November 16, 2026 public release. All {metadata['eligible']} records with valid chronology and at least 24 calendar months to develop entered the test. The {metadata['insufficient_followup']} remaining claims had shorter follow-up. The minimum follow-up among eligible records was {metadata['min_maturity_days']} days.
- A nationwide metadata query found all 642 positive records with the exact FEMA event tag in North Carolina. The scored roster covers every eligible exact-tag record. Nearby claims with a missing or different event tag fall outside this attribution rule. There was zero claim ID overlap across the trained hybrid, prior Florida surge study and external storm cohorts. It occurred after Beryl and before some other storms used to develop the frozen gate, so chronology varies across development events. NHC treated it as a potential tropical cyclone throughout its lifecycle.
- The same retrospective intake surrogate was used. For each claim, the cutoff was midnight UTC at opening or midnight after the loss, whichever came first. The archived NHC public advisory and broadcast clocks, with a one-hour buffer, supported the result. Snapshot property values have unknown intake vintages. The FEMA positive-payment target is assessed only at release.
- The archived event survey identified this as the sole additional FEMA-labelled U.S. event in the previously screened post-Beryl, mature window. The existing documented Florida named-storm inventory yielded zero previously unused and compatible in-domain events. These are coverage findings for the source and scope screened.
- The model weights and gate parameters remained frozen. The issue receipt predates target acquisition. The scored losses all occurred in 2024. The 2025 CPI-U value converts dollar purchasing power.

## Sensitivity with the earlier seven storms

Across eight events, the targeted rule narrowed the gap by **${pooled.gap_reduction/1e6:,.2f} million**. Claim-weighted RMSE fell **${abs(pooled.delta_claim_rmse):,.2f}** and storm-weighted RMSE rose **${pooled.delta_storm_rmse:,.2f}** against the unchanged hybrid. The joint criterion still failed. This sensitivity pools an already reported test with one new holdout.

[Scores by model](scores.csv) · [Pooled sensitivity](combined_sensitivity.csv) · [Nationwide attribution receipt](attribution_receipt.json) · [Pre-score issue receipt](issue.json) · [Score receipt](score_receipt.json) · [NHC advisory archive](https://www.nhc.noaa.gov/archive/2024/EIGHT.shtml) · [NHC event report](https://www.nhc.noaa.gov/data/tcr/AL082024_Eight.pdf)
"""
    (HERE/'README.md').write_text(report)
    print(report)
if __name__=='__main__':
    main()
