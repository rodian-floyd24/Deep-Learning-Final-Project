"""Apply the fixed hazard-height gate without access to a payment or event identity."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def predict(baseline, surge_upper_ft, freeze_path=HERE/'freeze.json'):
    spec = json.loads(freeze_path.read_text())
    baseline = np.asarray(baseline, dtype=np.float64)
    height = np.asarray(surge_upper_ft, dtype=np.float64)
    if height.shape != baseline.shape or not np.isfinite(baseline).all() or (baseline <= 0).any():
        raise ValueError('Invalid input pair for the frozen surge adjustment')
    if (height[np.isfinite(height)] < 0).any() or np.isinf(height).any():
        raise ValueError('An available local range must have a finite nonnegative upper bound')
    assert spec['operator'] == '>='
    eligible = height >= spec['threshold_ft']
    return np.where(eligible, spec['full_multiplier']*baseline, baseline)
