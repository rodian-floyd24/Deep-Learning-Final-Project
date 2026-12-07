# Prospective NFIP claim-intake register

The study ledger opened on November 29, 2026. It has no real enrollments yet. It can receive a participating insurer or claims administrator’s intake export and payment updates. The opening timestamp, each property snapshot, and the advisory availability time must come from the originating systems. Use provider-issued pseudonyms for the claim and insured building. Use the same building key across storms and provide a null key when it is unavailable.

## What gets recorded

Supply one JSON object or an array of objects to each command. The register accepts identical retries and rejects conflicting versions.

| Command | Record |
| --- | --- |
| `capture` | `provider`, `claim_key`, `property_key`, `storm` (canonical event ID), exact `opened_at`, `property_snapshot_at`, `property_receipt`, `features`, and `forecast`. |
| `payment` | `provider`, `claim_key`, exact `as_of`, `status` (`open` or `closed` from the source system), cumulative nominal-dollar `building_paid` (null means missing), and `receipt`. Append the current record and status at each planned valuation, including after month 24. |
| `seal` | `provider`, `storm`, `expected` whole-roster count, and `receipt` identifying the provider’s roster export. Sealing confirms all participating provider claims for the event have been registered. |
| `evaluate` | A fixed UTC valuation timestamp and annual CPI-U CSV with `year` and `cpi` columns. The loss-year CPI and the 2025 base must be present for all scored records. |

Use an ISO timestamp with a timezone offset for each `*_at` or `as_of` field. The `features` object contains `state`, `dateOfLoss`, `countyCode`, `occupancyType`, `totalBuildingInsuranceCoverage`, `originalConstructionDate`, `ratedFloodZone`, `numberOfFloorsInTheInsuredBuilding`, `elevatedBuildingIndicator`, `basementEnclosureCrawlspaceType` and `postFIRMConstructionIndicator`. These are the actual intake values. A `forecast` object contains `issued_at`, `available_at`, `upper_ft` and a source `receipt`. Its receipt should identify the matched local, above-ground NHC range and the archived copy received by intake. Use null when there is no eligible matched range. Save receipts in the provider’s system so the record can be independently audited. The register validates the timestamps supplied by that system.

```sh
python3 section4_prospective/intake/ledger.py --ledger section4_prospective/intake/study.sqlite status
python3 section4_prospective/intake/ledger.py --ledger section4_prospective/intake/study.sqlite capture --input /path/to/intake.json
python3 section4_prospective/intake/ledger.py --ledger section4_prospective/intake/study.sqlite payment --input /path/to/payment_update.json
python3 section4_prospective/intake/ledger.py --ledger section4_prospective/intake/study.sqlite seal --input /path/to/provider_storm_roster.json
```

## How the comparison works

The register runs the archived no-rain hybrid and the two archived 13.77% surge adjustments at capture. It saves the three predictions with the versioned input and reports its own recording time. The frozen inputs are fingerprinted in [protocol.json](protocol.json). Captures for the study must come from claims opened after enrollment starts. Losses from 2025 are excluded.

At a planned valuation, report the entire enrolled storm roster and let every claimant have at least 24 calendar months to develop. The severity comparison uses records with a source-confirmed closed claim and a positive building payment observed at or after that horizon. Report coverage and counts for open claims, zeros, missing amounts, missing payment updates and positive payments awaiting a mature update. If only some mature claims have closed, the scored comparison pertains to that subset. An outcome defined as paid by the exact 24-month anniversary would require dated transactions.

Compare total dollar shortfall, claim-weighted RMSE and RMSE with each storm equally weighted. Count repeat properties using the provider’s stable identifier and report equal-property RMSE as a sensitivity check. The primary rule passes only when it closes part of the dollar gap and neither RMSE rises.

The software was exercised with a simulated claim in a temporary ledger using the actual frozen models. Real intake capture requires access to a participating source system. The first 24-month outcome would be available in November 2028 at the earliest, if a claim opened when enrollment began.
