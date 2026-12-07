"""Describe how repeated weather dates affect the saved validation comparison. No refitting."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    pairs=pd.read_csv(HERE/'validation_predictions.csv')
    y=pairs.observed_2025usd
    sizes=pairs.weather_day.value_counts()
    largest=str(min(sizes[sizes==sizes.max()].index))
    assert pairs.id.is_unique and len(sizes)>1
    result=[]
    names=pd.read_csv(HERE/'metrics.csv').model.unique()
    for name in names:
        e=pairs[name]-y
        daily=pd.DataFrame({'square':e**2,'absolute':abs(e)}).groupby(pairs.weather_day).mean()
        other=e[pairs.weather_day!=largest]
        result.append(dict(model=name,validation_dates=len(daily),equal_date_rmse=np.sqrt(daily.square.mean()),
                           equal_date_mae=daily.absolute.mean(),omitted_date=largest,
                           claims_without_dominant_date=len(other),rmse_without_dominant_date=np.sqrt((other**2).mean()),
                           mae_without_dominant_date=abs(other).mean()))
    pd.DataFrame(result).to_csv(HERE/'date_sensitivity.csv',index=False)
    print(pd.DataFrame(result)[['model','equal_date_rmse','rmse_without_dominant_date']].to_string(index=False))


if __name__=='__main__':main()
