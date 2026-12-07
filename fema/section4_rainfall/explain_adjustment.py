"""Describe the adjustment gain at the original shrinkage, using only published pairs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    final = HERE / 'comparison'
    pairs_path = final / 'paired_fresh.parquet'
    parameters_path = HERE / 'models/run_01/parameters.json'
    model_freeze = HERE / 'models/run_01/model_freeze.json'
    receipt = json.loads((final / 'receipt.json').read_text())
    assert digest(pairs_path) == receipt['outputs'][pairs_path.name]
    assert digest(model_freeze) == receipt['binding']['model_freeze']
    model_files = json.loads(model_freeze.read_text())['model_and_development_files_sha256']
    assert digest(parameters_path) == model_files[parameters_path.name]
    settings = json.loads(parameters_path.read_text())
    pairs = pd.read_parquet(pairs_path)
    weights = {arm: options['adjustment']['weight'] for arm, options in settings.items()}
    actual = pairs.observed.to_numpy()
    def rmse(values):
        return np.sqrt(np.mean(np.square(values - actual)))

    ref_weight = weights['none']
    reference = rmse(pairs.adjustment_none)
    result = []
    for arm, weight in weights.items():
        gamma = pairs['gamma_' + arm].to_numpy()
        adjusted = pairs['adjustment_' + arm].to_numpy()
        # The model used adjusted = gamma * exp(weight * c). Recover its fitted log correction c.
        assert weight > 0 and (adjusted > 0).all() and (gamma > 0).all()
        correction = np.log(adjusted / gamma) / weight
        np.testing.assert_allclose(gamma * np.exp(weight * correction), adjusted, rtol=1e-14)
        fixed = rmse(gamma * np.exp(ref_weight * correction))
        selected = rmse(adjusted)
        gain_at_common_weight = reference - fixed
        difference_due_to_weight = fixed - selected
        np.testing.assert_allclose(gain_at_common_weight + difference_due_to_weight,
                                   reference - selected, rtol=0, atol=1e-9)
        result.append(dict(arm=arm, n=len(actual), reference_weight=ref_weight, selected_weight=weight,
                           no_rain_reference_rmse=reference, rain_arm_at_reference_weight_rmse=fixed,
                           selected_weight_rmse=selected, gain_with_weight_held_fixed=gain_at_common_weight,
                           extra_gain_from_selected_weight_on_that_arm=difference_due_to_weight,
                           full_procedure_gain=reference - selected))
    output = HERE / 'audit/adjustment_decomposition.csv'
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    print(output.read_text())


if __name__ == '__main__':
    main()
