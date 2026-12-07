"""Acquire a separate 2026 year-to-date Florida severity cohort with independent feature and label projections."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4_rainfall.claims import acquire as source

def run():
    # This process uses the existing acquisition implementation with this study's private cache.
    source.HERE = HERE
    source.ALL = "state eq 'FL' and yearOfLoss eq 2026"
    source.POS = source.ALL + " and amountPaidOnBuildingClaim gt 0"
    prior = json.loads((PROJECT / "section4_rainfall/claims/source/manifest.json").read_text())
    if source.signature() != prior["signature"]:
        raise ValueError("The current FEMA release has changed since the frozen baseline study")
    source.main()
    registry = {}
    for year in (2026,):
        query = f"state eq 'FL' and yearOfLoss eq {year}"
        counts = source.compact_count(query)
        bounds = {}
        for order in ("asc", "desc"):
            resp = source.fetch(source.BASE, {"$filter":query,"$select":"dateOfLoss,asOfDate",
                                             "$orderby":f"dateOfLoss {order}","$top":1})
            rec = resp.json()["NfipClaims"][0]
            if rec["asOfDate"] != prior["as_of"]:
                raise ValueError("The calendar inventory used a different vintage")
            bounds[order] = {"dateOfLoss":rec["dateOfLoss"], "url":resp.url}
        registry[year] = {"records_all_statuses": counts, "date_bounds": bounds}
    if source.signature() != prior["signature"]:
        raise ValueError("Provider refresh during inventory")
    source.write_json(HERE/"source/calendar_inventory.json", registry)

if __name__ == "__main__":
    run()
