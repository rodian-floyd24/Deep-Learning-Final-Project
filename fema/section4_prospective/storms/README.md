# Later whole-event holdout

The frozen no-rain hybrid predicted **$29,401,931.20** in building payments on **625** eligible North Carolina claims attributed by FEMA to Potential Tropical Cyclone Eight. FEMA recorded **$26,296,665.27** in payments, an overprediction of **$3,105,265.93**. Claim-weighted and storm-weighted RMSE were both **$49,651.03** because this test contains one whole event. All amounts are in 2025 dollars.

The six-foot rule, nine-foot rule, and targeted claim rule all left predictions unchanged. Across the three intake cutoff dates, the basin-wide archived forecast procedure found **3 feet** as the largest verified upper bound on any segment. With no qualifying claim, the holdout tests the baseline and how the frozen adjustment behaves when its trigger is absent. It supplies zero cases for judging whether an increase improves predictions.

## Design and checks

- FEMA tagged 642 North Carolina records with positive building payments to this event in the November 16, 2026 public release. All 625 records with valid chronology and at least 24 calendar months to develop entered the test. The 17 remaining claims had shorter follow-up. The minimum follow-up among eligible records was 734 days.
- A nationwide metadata query found all 642 positive records with the exact FEMA event tag in North Carolina. The scored roster covers every eligible exact-tag record. Nearby claims with a missing or different event tag fall outside this attribution rule. There was zero claim ID overlap across the trained hybrid, prior Florida surge study and external storm cohorts. It occurred after Beryl and before some other storms used to develop the frozen gate, so chronology varies across development events. NHC treated it as a potential tropical cyclone throughout its lifecycle.
- The same retrospective intake surrogate was used. For each claim, the cutoff was midnight UTC at opening or midnight after the loss, whichever came first. The archived NHC public advisory and broadcast clocks, with a one-hour buffer, supported the result. Snapshot property values have unknown intake vintages. The FEMA positive-payment target is assessed only at release.
- The archived event survey identified this as the sole additional FEMA-labelled U.S. event in the previously screened post-Beryl, mature window. The existing documented Florida named-storm inventory yielded zero previously unused and compatible in-domain events. These are coverage findings for the source and scope screened.
- The model weights and gate parameters remained frozen. The issue receipt predates target acquisition. The scored losses all occurred in 2024. The 2025 CPI-U value converts dollar purchasing power.

## Sensitivity with the earlier seven storms

Across eight events, the targeted rule narrowed the gap by **$19.02 million**. Claim-weighted RMSE fell **$42.83** and storm-weighted RMSE rose **$144.83** against the unchanged hybrid. The joint criterion still failed. This sensitivity pools an already reported test with one new holdout.

[Scores by model](scores.csv) · [Pooled sensitivity](combined_sensitivity.csv) · [Nationwide attribution receipt](attribution_receipt.json) · [Pre-score issue receipt](issue.json) · [Score receipt](score_receipt.json) · [NHC advisory archive](https://www.nhc.noaa.gov/archive/2024/EIGHT.shtml) · [NHC event report](https://www.nhc.noaa.gov/data/tcr/AL082024_Eight.pdf)
