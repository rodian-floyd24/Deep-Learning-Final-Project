"""Adversarial fixtures for Section 3 diagnostic joins, cut points, and dollar errors."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from PIL import Image

from section3.benchmark_diagnostics import (
    FIGURES, bin_numbers, build_diagnostics, calibration_edges, calibration_plot, calibration_rows,
    checked_records, subgroup_rows, tail_rows,
)


class TestDiagnosticTables(unittest.TestCase):
    def test_calibration_ties_constant_and_out_of_training_range(self):
        train = np.array([1.] * 4 + [2.] * 4 + [8.] * 2)
        edges = calibration_edges(train)
        np.testing.assert_array_equal(edges, [-np.inf, 2, 8, np.inf])
        validation = pd.DataFrame({"observed": [1., 3., 20.], "prediction": [0., 2., 30.]})
        rows = calibration_rows(train, validation)
        self.assertEqual([r["n"] for r in rows], [1, 1, 1])
        self.assertEqual([r["train_n"] for r in rows], [4, 4, 2])
        self.assertEqual(rows[-1]["bias"], 10)
        np.testing.assert_array_equal(bin_numbers([0., 8., 100.], edges), [1, 3, 3])
        constant = calibration_rows(np.repeat(6., 23), validation)
        self.assertEqual(len(constant), 1)
        self.assertEqual(constant[0]["n"], 3)
        rows = calibration_rows(train, validation.iloc[[0]])
        self.assertEqual(rows[1]["undefined_reason"], "No validation records")

    def test_tail_boundaries_metrics_and_error_share(self):
        data = pd.DataFrame({"observed": [1., 10., 20., 30.], "prediction": [2., 8., 20., 25.]})
        rows = tail_rows(data, total_sse=30, p90=10, p99=20)
        over90, over99, low, middle, high = rows
        self.assertEqual([r["n"] for r in (low, middle, high)], [1, 1, 2])
        self.assertAlmostEqual(over90["rmse"], np.sqrt(29/3))
        self.assertAlmostEqual(over99["sse_share"], 25/30)
        self.assertAlmostEqual(over99["bias"], -2.5)
        self.assertEqual(middle["mae"], 2)
        self.assertIn("constant", middle["undefined_reason"].lower())
        self.assertAlmostEqual(sum(r["sse_share"] for r in (low, middle, high)), 1)
        empty = tail_rows(data, total_sse=30, p90=20, p99=20)[3]
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["rmse"])

    def test_calibration_axis_contains_all_families_highest_bin(self):
        bins = pd.DataFrame({"family": ["B0", "B1", "B1"], "bin": [1, 1, 2], "n": [20, 10, 10],
                             "observed_mean": [20., 8., 38.], "predicted_mean": [19., 1., 200.]})

        def check_axes(fig, directory, index):
            try:
                limits = [ax.get_ylim() for ax in fig.axes]
                self.assertEqual(len(set(limits)), 1)
                self.assertLessEqual(limits[0][0], 0)
                self.assertGreater(limits[0][1], 200.)
            finally:
                plt.close(fig)

        with patch("section3.benchmark_diagnostics.save_figure", side_effect=check_axes):
            calibration_plot(bins, Path("."))

    def test_subgroups_missing_sparse_and_zero_error(self):
        data = pd.DataFrame({"observed": np.repeat(3., 31), "prediction": np.repeat(3., 31),
                             "loss_year": 2019, "occupancy_group": "residential",
                             "countyCode": [12086.] * 30 + [np.nan]})
        rows = subgroup_rows(data, total_sse=0)
        counties = {r["group_value"]: r for r in rows if r["group_field"] == "countyCode"}
        self.assertEqual(set(counties), {"12086", "<missing>"})
        self.assertEqual(counties["<missing>"]["n"], 1)
        self.assertTrue(counties["<missing>"]["sparse"])
        self.assertFalse(counties["12086"]["sparse"])
        self.assertIsNone(counties["<missing>"]["sse_share"])
        self.assertIn("zero", counties["<missing>"]["sse_share_undefined_reason"])

    def test_join_preserves_order_and_rejects_broken_keys_or_outcomes(self):
        meta = pd.DataFrame({"id": [32, 31], "split": "validation", "loss_year": 2019,
                             "occupancy_group": ["residential", "nonresidential"], "countyCode": [1, 2]})
        dev = {"id": np.array([31, 32]), "y": np.array([10., 20.]), "meta": meta}
        pred = pd.DataFrame({"id": [31, 32], "split": "validation", "observed": [10., 20.],
                             "raw_prediction": [-12., 15.], "prediction": [0., 15.]})
        good = checked_records(dev, pred, "validation")
        self.assertEqual(good["countyCode"].tolist(), [2, 1])
        with self.assertRaisesRegex(ValueError, "ID order"):
            checked_records(dev, pred.iloc[::-1], "validation")
        with self.assertRaisesRegex(ValueError, "observations"):
            checked_records(dev, pred.assign(observed=[20., 10.]), "validation")
        with self.assertRaisesRegex(ValueError, "Metadata join"):
            checked_records({**dev, "meta": meta.assign(id=[32, 77])}, pred, "validation")
        with self.assertRaises(pd.errors.MergeError):
            checked_records({**dev, "meta": meta.assign(id=[32, 32])}, pred, "validation")

    def test_synthetic_render_and_tables_use_all_records(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "results").mkdir()
            (out / "predictions").mkdir()
            dev = {}
            for split, start, n in [("train", 0, 31), ("validation", 100, 12)]:
                ids = np.arange(start, start+n)
                y = np.arange(1., n+1) ** 2 + start
                meta = pd.DataFrame({"id": ids, "split": split,
                                     "loss_year": 2017 if split == "train" else 2019,
                                     "occupancy_group": "residential", "countyCode": 12011})
                dev[split] = {"id": ids, "y": y, "meta": meta}
                predictions = []
                for family in ["B0", "B1"]:
                    raw = (np.repeat(dev["train"]["y"].mean(), n) if family == "B0"
                           else y - 20.)
                    predictions.append(pd.DataFrame({
                        "id": ids, "split": split, "family": family, "candidate_id": family+"-1",
                        "observed": y, "raw_prediction": raw, "prediction": np.maximum(raw, 0),
                    }))
                pd.concat(predictions).to_parquet(out / "predictions" / f"{split}.parquet")
            comparison = pd.DataFrame({
                "family": ["B0","B1"], "candidate_id":["B0-1","B1-1"],
                "selected_overall":[True, False], "status":"eligible", "train_rmse":[10.,20.],
                "train_mae":[9.,15.], "validation_rmse":[11.,23.], "validation_mae":[8.,17.],
            })
            comparison.to_csv(out / "results/family_comparison.csv",index=False)
            info = build_diagnostics(dev, {}, out)
            self.assertEqual(info["validation_n"], 12)
            self.assertEqual(info["tail_thresholds"]["p90"], 28.**2)
            calibration = pd.read_csv(out / "results/calibration_bins.csv")
            self.assertEqual(calibration.groupby("family")["n"].sum().to_dict(), {"B0":12,"B1":12})
            errors = pd.read_parquet(out / "results/validation_errors.parquet")
            self.assertEqual(len(errors), 24)
            self.assertTrue(np.array_equal(errors["residual"], errors["observed"]-errors["prediction"]))
            self.assertEqual(set(json.loads((out/"results/diagnostics_summary.json").read_text())["figures"]),set(FIGURES))
            for filename in FIGURES:
                with Image.open(out / "figures" / filename) as fig:
                    self.assertGreater(fig.width, 500)
                    self.assertGreater(fig.height, 350)
                    fig.verify()


if __name__ == "__main__":
    unittest.main()
