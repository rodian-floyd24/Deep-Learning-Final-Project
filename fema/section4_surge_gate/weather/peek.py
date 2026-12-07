"""Inspect provisional ranges in date-selected WMO copies while verification is in progress."""
from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'archive'))
from process import afos_records,parse_ranges,cutoffs
def main():
    df,errors=afos_records();df['issue']=df[['printed_utc','wmo_utc']].max(axis=1)
    rows=[]
    for ck in cutoffs():
        g=df[(df.issue>ck-pd.Timedelta(hours=24))&(df.issue<ck-pd.Timedelta(hours=1))]
        for _,z in g.groupby('storm_id'):
            r=z.sort_values(['issue','advisory_id']).iloc[-1]
            vals,status=parse_ranges(r.raw_text)
            rows.extend([dict(storm_id=r.storm_id,date=str(ck.date()),label=label,upper=h) for label,l,h in vals])
    pd.DataFrame(rows).drop_duplicates().to_csv(ROOT/'preliminary_ranges.csv',index=False)
    print(len(rows),'provisional weather rows; unresolved WMO',errors[:2])
if __name__=='__main__':main()
