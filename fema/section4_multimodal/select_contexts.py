"""Select a geographically bounded Tampa Bay pilot using claim intake metadata alone."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
COUNTIES={'12057':'Hillsborough','12103':'Pinellas','12101':'Pasco','12081':'Manatee','12115':'Sarasota'}


def main():
    frames=[]
    for split,years,deadline in [('train',range(2015,2019),'2019-01-01'),('validation',range(2019,2021),'2024-01-01')]:
        path=PROJECT/'section4_rainfall/claims/prepared'/f'metadata_{split}.parquet'
        d=pd.read_parquet(path,columns=['id','dateOfLoss','openDate','countyCode','intake_valid'])
        d=d[d.intake_valid & d.openDate.lt(deadline) & d.dateOfLoss.dt.year.isin(years) & d.countyCode.isin(COUNTIES)].copy()
        d['day']=d.dateOfLoss.where(d.dateOfLoss<d.openDate,d.openDate-pd.Timedelta(days=1))
        d=d[d.day.dt.year==d.dateOfLoss.dt.year]
        d['split']=split
        frames.append(d)
    claims=pd.concat(frames,ignore_index=True)
    counts=claims.groupby('day').size().rename('n').reset_index().sort_values(['n','day'],ascending=[False,True])
    days=[]
    for _,group in counts.groupby(counts.day.dt.year,sort=True):
        picked=[]
        for day in group.day:
            if all(abs((day-other).days)>=10 for other in picked):
                picked.append(day)
            if len(picked)==5:
                break
        days.extend(picked)
    claims=claims[claims.day.isin(days)].copy()
    claims['context_id']=claims.countyCode+'_'+claims.day.dt.strftime('%Y%m%d')
    keys=claims[['split','day','countyCode','context_id']].drop_duplicates().sort_values(['day','countyCode'])
    centroids=pd.read_csv(PROJECT/'section4_rainfall/rain/county_stations.csv',dtype={'countyCode':str}).set_index('countyCode')
    keys['latitude']=keys.countyCode.map(centroids.county_lat)
    keys['longitude']=keys.countyCode.map(centroids.county_lon)
    keys['county_name']=keys.countyCode.map(COUNTIES)
    keys['weather_day']=keys.day.dt.strftime('%Y-%m-%d')
    keys['anchor_utc']=keys.weather_day+'T18:00:00Z'
    keys['intake_cutoff_utc']=(keys.day+pd.Timedelta(days=1)).dt.strftime('%Y-%m-%dT00:00:00Z')
    keys=keys.rename(columns={'countyCode':'county_fips'})[['context_id','split','county_fips','county_name','weather_day','anchor_utc','intake_cutoff_utc','latitude','longitude']]
    assert keys.context_id.is_unique and keys.weather_day.nunique()==30 and len(set(keys.split))==2
    assert claims.id.is_unique and claims.day.lt(claims.openDate).all()
    keys.to_csv(HERE/'context_keys.csv',index=False)
    claims[['id','split','context_id','dateOfLoss','openDate']].sort_values(['split','id']).to_csv(HERE/'claim_keys.csv',index=False)
    print(keys.groupby('split').size().to_dict(),claims.groupby('split').size().to_dict())


if __name__=='__main__':
    main()
