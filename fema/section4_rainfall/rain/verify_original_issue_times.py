"""Independently check a deterministic sample of claim-contributing raw CLI bulletins.

This reads frozen inputs only. The supplemental result is written to timestamp_sample.json.
"""
from collections import Counter
from datetime import datetime, time, timedelta, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parent
UTC = timezone.utc
SPLITS = ("train", "validation", "fresh")
STATION_ZONES = {"PNS": "America/Chicago"}


def selected():
    daily = pd.read_parquet(ROOT / "parsed_reports.parquet")
    keys = {}
    for split in SPLITS:
        cols = [f"bulletin_d{d}" for d in range(3)]
        claims = pd.read_parquet(ROOT / f"claims_{split}.parquet", columns=["rain_eligible", *cols])
        keys[split] = set(claims.loc[claims.rain_eligible, cols].to_numpy().flatten())
    contributing = daily.loc[daily.bulletin.isin(set.union(*keys.values()))].copy()
    # Bulletin digest ranks are fixed by the original bytes. No fitted model or outcome is accessed.
    contributing = contributing.sort_values("bulletin")
    samples = [contributing.groupby("archive", sort=False).head(1)]
    # Deliberately include issue-month rollover for every station with such records.
    r = contributing[contributing.climate_day.dt.month != contributing.issue.dt.month]
    samples.append(r.groupby("station", sort=False).head(2))
    # Include multiple seasons in both bureau time zones, issue dates spanning UTC midnight when present,
    # and cases in which the two labeled issue times disagree.
    samples.append(contributing.groupby(["station", contributing.issue.dt.quarter], sort=False).head(1))
    time_diff = contributing[contributing.body_issue.ne(contributing.wmo_issue)]
    samples.append(time_diff.groupby("station", sort=False).head(2))
    midnight = contributing[contributing.body_issue.dt.date.ne(contributing.wmo_issue.dt.date)]
    samples.append(midnight.groupby("station", sort=False).head(2))
    sample = pd.concat(samples).drop_duplicates("bulletin").sort_values(["archive", "bulletin"])
    return sample, keys, len(contributing)


def verify_block(raw, row):
    lines = raw.decode("ascii", errors="replace").upper().splitlines()
    pil = next(i for i, line in enumerate(lines) if line.strip() == "CLI" + row.station)
    wmo = next(line.strip().split() for line in reversed(lines[:pil]) if
               re.fullmatch(r"[A-Z]{4}[0-9]{2} [A-Z]{4} [0-9]{6}", line.strip()))
    mnd = next(line.split() for line in lines[pil:] if
               re.fullmatch(r"\s*[0-9:]+\s*[AP]M (?:CST|CDT|EST|EDT) [A-Z]{3} [A-Z]{3,9} \d{1,2},? \d{4}\s*", line))
    clock, part, abbreviation, weekday, month, day, year = mnd
    local_day = datetime.strptime(f"{day.rstrip(',')} {month[:3]} {year}", "%d %b %Y")
    rawtime = clock.replace(":", "").zfill(4)
    hhmm = datetime.strptime(f"{rawtime} {part}", "%I%M %p").time()
    local = datetime.combine(local_day.date(), hhmm)
    zone = ZoneInfo(STATION_ZONES.get(row.station, "America/New_York"))
    aware = [local.replace(tzinfo=zone, fold=fold) for fold in [0, 1]]
    actual_mnd = {x.astimezone(UTC) for x in aware if x.tzname() == abbreviation}
    assert len(actual_mnd) == 1 and local.strftime("%a").upper() == weekday, (row.bulletin, mnd)
    actual_mnd = actual_mnd.pop()

    # Recover the WMO month/year from the *raw climate day*, independently of the printed issue
    # date, archived pandas times and production parser.
    title = re.search(r"CLIMATE SUMMARY FOR\s+([A-Z]+)\s+(\d{1,2}),?\s+(\d{4})\s*\.{2,}", "\n".join(lines))
    month, d, yr = title.groups()
    climate = datetime.strptime(f"{month[:3]} {d} {yr}", "%b %d %Y").date()
    digits = wmo[2]
    candidates = [climate + timedelta(days=i) for i in range(1, 5)]
    issue_days = [d for d in candidates if d.day == int(digits[:2])]
    assert len(issue_days) == 1, (row.bulletin, climate, wmo)
    actual_wmo = datetime.combine(issue_days[0], time(int(digits[2:4]), int(digits[4:]), tzinfo=UTC))
    direct = max(actual_mnd, actual_wmo)
    assert climate == row.climate_day.date()
    assert (actual_wmo, actual_mnd, direct) == (row.wmo_issue, row.body_issue, row.issue), (row.bulletin, wmo, mnd)
    return dict(bulletin=row.bulletin, archive=row.archive, station=row.station, abbreviation=abbreviation,
                climate_day=str(climate), issue_utc=direct.isoformat(), wmo_utc=actual_wmo.isoformat(),
                body_utc=actual_mnd.isoformat(), rollover=direct.month != climate.month,
                issue_dates_differ=actual_wmo.date() != actual_mnd.date())


def main():
    sample, keys, n = selected()
    records = []
    for archive, rows in sample.groupby("archive"):
        refs = {r.bulletin: r for r in rows.itertuples(index=False)}
        content = gzip.decompress((ROOT / "source" / "bulletins" / archive).read_bytes())
        for block in content.split(b"\x03"):
            identifier = sha256(block).hexdigest()
            if identifier in refs:
                records.append(verify_block(block, refs.pop(identifier)))
        assert not refs, (archive, list(refs))
    assert len(records) == len(sample)
    counts = dict(contributing_distinct_bulletins=n, sampled_bulletins=len(records), source_archives=sample.archive.nunique(),
                  stations=sample.station.nunique(), time_zones=dict(Counter(r["abbreviation"] for r in records)),
                  climate_to_issue_month_rollover=sum(r["rollover"] for r in records),
                  differing_utc_dates_between_headers=sum(r["issue_dates_differ"] for r in records),
                  differing_issue_minutes=sum(r["wmo_utc"] != r["body_utc"] for r in records),
                  represented_by_split={s: len(set(sample.bulletin) & keys[s]) for s in SPLITS},
                  source_by_year=[min(r["climate_day"] for r in records),max(r["climate_day"] for r in records)])
    payload = {"status": "PASS", "checks": counts, "sample": records}
    (ROOT / "timestamp_sample.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
