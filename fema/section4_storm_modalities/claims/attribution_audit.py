"""Describe FEMA claim-date alignment with the corresponding NHC cyclone record; no outcomes."""
from datetime import date, timedelta
import gzip
from pathlib import Path
import re

import numpy as np
import pandas as pd

from roster import HERE, PROJECT, RELEASE, PREPARED, digest, write_json


def read_2024_names():
    import json
    frames = []
    for page in json.loads((HERE / 'events_2024_source.json').read_text())['pages']:
        source = HERE / page['file']
        assert digest(source) == page['sha256']
        with gzip.open(source,'rt') as f:
            records = json.load(f)['NfipClaims']
            frames.append(pd.DataFrame.from_records(records,columns=['floodEvent','ficoNumber','eventDesignationNumber']))
    return pd.concat(frames,ignore_index=True)


def main():
    roster = pd.read_parquet(HERE / 'roster.parquet')
    selected = set(roster.storm_id)
    historic = pd.read_parquet(RELEASE / 'cohort.parquet',columns=['floodEvent','ficoNumber','eventDesignationNumber'],filters=[('loss_year','>=',2011)])
    pages = read_2024_names()
    labels = pd.concat([historic,pages[historic.columns]],ignore_index=True)
    coded = {}
    for code in ('ficoNumber','eventDesignationNumber'):
        named = labels.floodEvent.str.match(r'^(Hurricane|Tropical Storm) ',na=False)
        pairs = labels.loc[named & labels[code].notna(),[code,'floodEvent']].drop_duplicates()
        coded[code] = dict(named_storm_codes=int(pairs[code].nunique()),
                           codes_with_conflicting_named_labels=int((pairs.groupby(code).size() > 1).sum()),
                           rows_without_name_but_populated_code=int((labels.floodEvent.isna() & labels[code].notna()).sum()),
                           rows_outside_named_cohort_matching_named_code=int((~named & labels[code].isin(pairs[code])).sum()))
        assert all(v == 0 for k,v in coded[code].items() if k != 'named_storm_codes')
    write_json(HERE / 'code_crosswalk_check.json',coded)
    dates = {}
    sid = None
    with gzip.open(HERE / 'hurdat2.txt.gz','rt') as f:
        for line in f:
            if re.match(r'^AL[0-9]{6},',line):
                sid = line.split(',')[0]
            elif sid in selected:
                text = line.split(',',1)[0].strip()
                dates.setdefault(sid,[]).append(date.fromisoformat(text))
    baseline_ids = {}
    for split in ('train','validation'):
        keys = np.load(PROJECT / 'section4_rainfall/models/run_01' / f'common_{split}_ids.npy',allow_pickle=False)
        meta = pd.read_parquet(PREPARED / f'metadata_{split}.parquet',columns=['id','dateOfLoss','openDate']).set_index('id').loc[keys]
        baseline_ids[split] = {'loss_years':sorted(int(x) for x in meta.dateOfLoss.dt.year.unique()),'rows':len(meta),
               'late_after_2020_open_years':{int(k):int(v) for k,v in meta.loc[meta.openDate.ge('2021-01-01')].openDate.dt.year.value_counts().sort_index().items()},
               'latest_open_date':str(meta.openDate.max().date()),'test_roster_id_overlap':int(roster.loc[roster.split.eq('test'),'id'].isin(keys).sum())}
        assert baseline_ids[split]['test_roster_id_overlap'] == 0
    write_json(HERE / 'baseline_chronology.json',baseline_ids)
    rows = []
    for storm,g in roster.groupby('storm_id',sort=True):
        start,end = min(dates[storm]),max(dates[storm])
        before = g.loss_date.lt(pd.Timestamp(start)-timedelta(days=1))
        after = g.loss_date.gt(pd.Timestamp(end)+timedelta(days=1))
        rows.append({'storm_id':storm,'name':g.storm_name.iloc[0],'split':g.split.iloc[0], 'n':len(g),
                     'NHC_first_date_UTC':start,'NHC_last_date_UTC':end,'first_claim_loss_date':g.loss_date.min().date(),
                     'last_claim_loss_date':g.loss_date.max().date(),'before_NHC_first_minus_one_day':int(before.sum()),
                     'after_NHC_last_plus_one_day':int(after.sum())})
    pd.DataFrame(rows).to_csv(HERE / 'storm_dates.csv',index=False)


if __name__ == '__main__':
    main()
