# Florida flood claims follow-up

The Florida benchmark was extended to 2024, and the frozen surge rule was scored on an additional held-out event. The 2024 Florida results still favor ordinary least squares (OLS) on root mean squared error (RMSE). The additional event supplied zero six-foot forecasts. A separate intake register is ready to record claims opening under a participating insurer’s study. All retrospective scoring used frozen models and excluded 2025 losses.

## Does the Florida ranking hold across loss years?

The three original models exactly reproduced their 46,414 forecasts from the 2021–2023 test. The table adds a new scoring period for those models. The original rainfall study had already used the 2024 extract. The 2024 comparison uses the published positive building payment as of the November 16, 2026 release and requires at least 24 calendar months since claim opening.

| Loss year | Eligible claims | OLS RMSE | Gamma RMSE | Neural network RMSE |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 441 | $66,458 | $58,028 | **$54,825** |
| 2022 | 37,586 | **$282,266** | $287,245 | $289,347 |
| 2023 | 8,387 | **$80,453** | $80,680 | $81,311 |
| 2024 | 64,826 | **$169,919** | $171,020 | $173,711 |

2022 supplied **80.98%** of the original Florida test claims. OLS still led after each year received equal weight in the calculation. Removing 2022 gave Gamma the lowest RMSE, by **$111** over OLS. The 2021 neural lead came from 441 claims.

Helene and Milton were entire events held out from the original Florida model development. The test includes the maturity-qualified Florida claims, 46,778 for Helene and 15,312 for Milton. OLS led on both and on equal-storm RMSE across the pair. Gamma had the lowest 2024 mean absolute error ($81,060) and came closest to the portfolio total, predicting **$3.227B of $7.055B** observed. About 96% of the 2024 claims came from these two storms. This is a retrospective severity test based on published records. [Year and storm scores](florida/scores.csv) · [Chart](florida/rmse_by_loss_year.png) · [Reproduction](florida/README.md)

## Does the six-foot surge adjustment travel to another storm?

The new test covered all **625 maturity-eligible, positive FEMA-tagged North Carolina claims** from Potential Tropical Cyclone Eight in September 2024. A nationwide query found all 642 positive claims with that exact event tag in North Carolina. Of those, 17 had less than 24 months of follow-up at the release. The 625 scored IDs had zero overlap with the earlier surge procedures. The forecasts for this retrospective test were frozen before payment amounts were retrieved. The verified advisory ranges available by the historical intake cutoffs reached at most **3 feet**, so the **13.77%** increase applied to zero claims.

All arms predicted **$29.40M** versus **$26.30M** observed, an overprediction of **$3.11M**. Claim- and storm-weighted RMSE were both **$49,651** for this single event. It verifies how the rule behaves when the trigger stays off. Its location and loss timing are held out by event. September 2024 is after Beryl and precedes some storms used in earlier rule development. [New-event scores](storms/scores.csv) · [Data and advisory provenance](storms/README.md)

Across the prior seven storms plus this event, the targeted rule closed **$19.02M** of the **$5.85B** baseline dollar gap. Claim-weighted RMSE fell **$42.83** and equal-storm RMSE rose **$144.83**. The rule still misses the original success criterion. The no-rain hybrid remains the storm default. [Eight-event sensitivity](storms/combined_sensitivity.csv)

## Can we group properties and start a true intake study?

The complete public Florida extract, with 234,473 records and 84 documented fields, has a unique ID for each record. It lacks the persistent insured-building ID needed to follow repeat claims. Redacted geography pools many claims in each bucket. The public opening date also lacks a time of day, and the most recent release does not show what each property field said at intake. FEMA's public data guidance confirms that claim and policy linkage keys are withheld. [OpenFEMA field dictionary](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3) · [FEMA data FAQ](https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data) · [Project field audit](identity/README.md)

I initialized the prospective register on November 29, 2026. It saves source-stamped property details, the advisory and frozen estimates at intake, then accepts dated payment and status updates. It includes a check for a sealed provider roster, a 24-calendar-month minimum, and a property-weighted sensitivity analysis when a valid provider building key is present. I exercised capture, frozen-model inference, duplicate deliveries, payment updates and scoring using a simulated claim in a temporary ledger. The study ledger has **zero real intake records**. It needs an insurer or claims administrator’s timestamped intake and payment feed, with a persistent building key for the property comparison. [Intake register and schema](intake/README.md) · [Frozen study protocol](intake/protocol.json)

Twenty-four months of elapsed time establish follow-up duration. Among the original Florida modeling records, 4,807 had a later most-recent payment date. The prospective comparison requires a source-confirmed closed positive claim and reports the full roster and outcome coverage alongside the scores.
