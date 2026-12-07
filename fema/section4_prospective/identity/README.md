# Property linkage and intake-date audit

The public OpenFEMA claims extract supports matching records within a release and identifying the calendar day each claim opened. A property-disjoint test and a test using verified claim-intake features require a partner's property key and timestamped intake records. The audit used metadata fields only and did not inspect claim payment amounts.

## Property grouping

The 234,473 Florida source records match all 84 documented fields. Every `id` is unique, and FEMA defines it as a record identifier. FEMA also explains that the public data omit a key for linking specific claims to policies. The public extract withholds addresses and repetitive-loss identifiers and rounds latitude and longitude to one decimal place. A shared geographic location does not establish a shared insured structure. FEMA's insurance manual also distinguishes separate buildings that share an address. [OpenFEMA v3 field dictionary](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3) · [FEMA's NFIP data FAQ](https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data) · [FEMA Flood Insurance Manual, “Multiple Buildings at the Same Address”](https://www.fema.gov/sites/default/files/documents/fema_april-2024-nfip-flood-insurance-manual.pdf)

| Public geographic fields | Complete records | Records sharing a geographic bucket | Largest bucket |
| --- | ---: | ---: | ---: |
| Latitude and longitude | 234,407 | 234,295 | 6,874 |
| ZIP code and census block group | 233,484 | 230,117 | 1,416 |
| County, ZIP code, census block group, latitude and longitude | 233,484 | 229,231 | 1,415 |

These are counts of records within redacted geographic buckets. They do not estimate repeat losses or the number of properties. To run the property test, obtain a custodian-generated pseudonymous insured-building key that persists across claims and policy renewals. Keep address and building crosswalks with the custodian. Verify scope, persistence, treatment of multiple buildings and units, missingness and ID reuse before constructing splits. For a new-property test, remove historical rows for each holdout property before fitting any models, and verify that training, validation and test property sets are disjoint. For a forward-time test of the already-frozen models, use the verified key to report results by known versus new property and to quantify repeated-property dependence.

## Intake and payment development

| Public field or archive | What it can establish |
| --- | --- |
| `dateOfLoss` | When the water was first reported to have entered the insured building. A blank timestamp component can appear as midnight. |
| `openDate` | Calendar date the claim opened in the source system. None of the 234,473 Florida source records supplies a time of day. |
| `asOfDate` | Source creation or most recent update as represented in the release. Every Florida row had the same as-of day, later than opening. The retained extract does not contain field-by-field state as it appeared at opening. |
| `mostRecentPaymentDate` | Latest reported payment date. Among the Florida modeling cohort, 4,807 had a latest payment more than 24 calendar months after opening. |
| Archived surge advisories | Of 91,480 claims in the previous seven-storm test, 58,362 had an advisory timestamped as available by the analysis's midnight UTC cutoff and zero joined advisories were issued after that cutoff. The cutoff is a historical approximation. The check verifies the advisory clock, not the timing of the claim inputs. |

The 24-month minimum measures elapsed follow-up. It does not identify closed claims or reveal the cumulative payment on the exact 24-month anniversary. For follow-up, use the partner's dated payment ledger and define the desired endpoint before evaluation. Report 24-month cumulative building payments separately from ultimate or latest available paid amounts, and distinguish observed zero from missing outcomes.

FEMA's claims manual defines written notice of loss as the beginning of the claim and instructs insurers to collect information such as location and coverage at that point. For a genuinely prospective test, append the actual time the notice enters the insurer's system, immutable source-stamped feature records, forecast source and release timestamps, the two frozen estimates, and the decision-rule version. Link those records to later payment transactions through a pseudonymous claim key. [FEMA Claims Manual, “Notice of Loss”](https://www.fema.gov/sites/default/files/documents/fema_nfip_claims-manual_062025.pdf)

## Reproduce the audit

From the project root, run `python3 section4_prospective/identity/audit.py`. The script reads only clock, release-record and geographic fields. Public claim date counts (local input) · Geography bucket counts (local input) · [Receipt](receipt.json)
