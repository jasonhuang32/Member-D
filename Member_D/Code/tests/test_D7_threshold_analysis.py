import unittest
from PIL import Image
from src.D7_threshold_training import (
    ROOT,
    R,
    M,
    DATA,
    C,
    T,
    joblib,
    config,
    digest,
    read,
    pd,
    np,
    prepare,
    metrics,
    score,
    confusion_matrix,
    inputs,
)


class TestD7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.tr, cls.te, cls.fold, _, cls.spec = prepare()
        cls.p = read("D7_threshold_test_predictions").set_index(
            "row_id", verify_integrity=True
        )

    def test_partition(self):
        pd.testing.assert_frame_equal(
            self.te[self.p.columns.intersection(self.te.columns)],
            self.p[self.p.columns.intersection(self.te.columns)],
            check_exact=True,
        )
        self.assertEqual(len(self.p), 194)
        for k in range(1, 6):
            v = self.fold == k
            self.assertFalse(set(self.tr.group_id[v]) & set(self.tr.group_id[~v]))
            for t in T:
                self.assertEqual(set(self.tr.loc[v, f"deal_label_{t}"]), set(C))

    def test_models(self):
        for t, m in config(M / "D7_threshold_model_metadata.json")["models"].items():
            path = ROOT / m["path"]
            self.assertEqual(digest(path), m["sha256"])
            model = joblib.load(path)
            self.assertEqual(model[-1].get_params(), self.spec["parameters"])
            np.testing.assert_array_equal(
                model.predict(self.te[self.spec["features"]]),
                self.p["prediction_threshold_" + t],
            )
        old = read("D6_test_predictions").set_index("row_id")
        np.testing.assert_array_equal(
            old.loc[self.p.index, "best_model_prediction"],
            self.p.prediction_threshold_15,
        )

    def test_scores_and_majorities(self):
        for row in read("D7_test_results").itertuples():
            t = row.threshold
            y = self.p[f"deal_label_{t}"]
            if row.model == "Dummy":
                p = self.p[f"dummy_prediction_{t}"]
                self.assertTrue((p == self.tr[f"deal_label_{t}"].mode()[0]).all())
            else:
                p = self.p[f"prediction_threshold_{t}"]
                m = confusion_matrix(y, p, labels=C)
                for pre, x in [("", m), ("normalized_", m / m.sum(axis=1)[:, None])]:
                    np.testing.assert_allclose(
                        read("D7_" + pre + "confusion_matrices").query("threshold==@t")[
                            C
                        ],
                        x,
                    )
            self.assertTrue(p.isin(C).all())
            for k, v in score(y, p)[0].items():
                self.assertAlmostEqual(getattr(row, k), v)

    def test_cv(self):
        f = read("D7_cv_fold_results")
        self.assertEqual(len(f), 30)
        for row in read("D7_cv_results").itertuples():
            a = f[(f.threshold == row.threshold) & (f.model == row.model)]
            self.assertEqual(a.fold.nunique(), 5)
            for k in metrics:
                self.assertAlmostEqual(getattr(row, k), a[k].mean())
                self.assertAlmostEqual(getattr(row, k + "_std"), a[k].std(ddof=0))

    def test_stability(self):
        for name, x, prefix in [
            ("vehicle_threshold_stability", self.d, "deal_label_"),
            ("prediction_stability", self.p, "prediction_threshold_"),
        ]:
            z = read("D7_" + name).set_index("row_id")
            a, b, c = [x[prefix + str(t)] for t in T]
            np.testing.assert_array_equal(z.stable, (a == b) & (b == c))
            bad = ((a != b) & (b != "Fair")) | ((b != c) & (c != "Fair"))
            if x is self.d:
                self.assertFalse(bad.any())
            else:
                np.testing.assert_array_equal(z.nonmonotone, bad)

    def test_earlier_files(self):
        self.assertEqual(
            inputs(), read("D7_input_hashes").set_index("file").before.to_dict()
        )

    def test_files(self):
        paths = {p.name: p for p in ROOT.glob("*/D7_*") if p.is_file()}
        self.assertFalse(
            set(
                [
                    "D7_classifier_threshold_10.joblib",
                    "D7_classifier_threshold_20.joblib",
                    "D7_threshold_model_metadata.json",
                    "D7_experiment_config.json",
                    "D7_class_distribution.csv",
                    "D7_split_class_distribution.csv",
                    "D7_class_imbalance_analysis.csv",
                    "D7_data_leakage_validation.csv",
                    "D7_cv_fold_distribution.csv",
                    "D7_cv_results.csv",
                    "D7_cv_fold_results.csv",
                    "D7_test_results.csv",
                    "D7_generalisation_comparison.csv",
                    "D7_dummy_baseline_comparison.csv",
                    "D7_model_vs_baseline.csv",
                    "D7_per_class_metrics.csv",
                    "D7_classification_reports.csv",
                    "D7_confusion_matrices.csv",
                    "D7_normalized_confusion_matrices.csv",
                    "D7_error_severity_comparison.csv",
                    "D7_label_transition_matrices.csv",
                    "D7_label_transition_summary.csv",
                    "D7_label_monotonicity_validation.csv",
                    "D7_vehicle_threshold_stability.csv",
                    "D7_prediction_stability.csv",
                    "D7_threshold_stability_summary.csv",
                    "D7_threshold_test_predictions.csv",
                    "D7_threshold_tradeoff_analysis.md",
                    "D7_threshold_summary.csv",
                    "D7_threshold_sensitivity_report.md",
                    "D7_class_distribution_comparison.png",
                    "D7_class_imbalance_comparison.png",
                    "D7_cv_performance_comparison.png",
                    "D7_test_performance_comparison.png",
                    "D7_per_class_f1_comparison.png",
                    "D7_per_class_recall_comparison.png",
                    "D7_threshold_10_confusion_matrix.png",
                    "D7_threshold_15_confusion_matrix.png",
                    "D7_threshold_20_confusion_matrix.png",
                    "D7_confusion_matrix_comparison.png",
                    "D7_normalized_confusion_matrix_comparison.png",
                    "D7_baseline_comparison.png",
                    "D7_label_transition_heatmaps.png",
                    "D7_price_deviation_thresholds.png",
                    "D7_vehicle_threshold_stability.png",
                ]
            )
            - paths.keys()
        )
        for p in paths.values():
            if p.suffix == ".csv":
                df = pd.read_csv(p)
                self.assertTrue(
                    len(df) > 0 and df.dataset_status.eq("Provisional").all()
                )
            elif p.suffix == ".json":
                self.assertTrue(config(p))
            elif p.suffix == ".md":
                self.assertIn("Provisional", p.read_text(encoding="utf8"))
            elif p.suffix == ".png":
                with Image.open(p) as im:
                    self.assertAlmostEqual(im.info["dpi"][0], 300, places=1)
                    im.load()


if __name__ == "__main__":
    unittest.main()
