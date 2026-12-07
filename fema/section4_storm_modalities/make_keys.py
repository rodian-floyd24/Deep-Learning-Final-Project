"""Create every county-day weather request for the dated, explicitly named storm cohort."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    d=pd.read_parquet(HERE/'claims/roster.parquet')
    assert d.id.is_unique and d.id.notna().all()
    loss=pd.to_datetime(d.loss_date,utc=True).dt.normalize()
    opened=pd.to_datetime(d.open_date,utc=True).dt.normalize()
    assert opened.ge(loss).all()
    day=loss.where(loss<opened,opened-pd.Timedelta(days=1))
    assert pd.to_datetime(d.weather_day,utc=True).eq(day).all()
    assert (d.groupby('storm_id').split.nunique()==1).all()
    d=d.copy()
    d['county_fips']=d.county_fips.astype('string')
    cent=pd.read_csv(HERE.parent/'section4_rainfall/rain/county_stations.csv',dtype={'countyCode':str}).set_index('countyCode')
    d['latitude']=d.county_fips.map(cent.county_lat)
    d['longitude']=d.county_fips.map(cent.county_lon)
    d['weather_day']=day.dt.strftime('%Y-%m-%d')
    derived=d.county_fips+'_'+day.dt.strftime('%Y%m%d')
    geo=d.latitude.notna() & d.longitude.notna()
    assert d.loc[geo,'context_id'].eq(derived.loc[geo]).all()
    d['anchor_utc']=d.weather_day+'T18:00:00Z'
    d['intake_cutoff_utc']=(day+pd.Timedelta(days=1)).dt.strftime('%Y-%m-%dT00:00:00Z')
    assert pd.to_datetime(d.intake_cutoff_utc,utc=True).le(opened).all()
    keys=d.loc[geo,['context_id','split','county_fips','weather_day','anchor_utc','intake_cutoff_utc','latitude','longitude']].drop_duplicates().sort_values(['weather_day','county_fips'])
    assert keys.context_id.is_unique and np.isfinite(keys[['latitude','longitude']]).all().all()
    temp=HERE/'context_keys.partial'
    keys.to_csv(temp,index=False)
    temp.replace(HERE/'context_keys.csv')
    print('Contexts',len(keys),'dates',keys.weather_day.nunique(),'claim counts',d.groupby('split').size().to_dict())


if __name__=='__main__':
    main()
