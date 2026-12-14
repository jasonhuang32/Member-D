import unittest, ast
from PIL import Image
import numpy as np
import pandas as pd
from src.D6_model_evaluation import R, ROOT, C, MODELS, DATA, KEY, digest, M, SOURCE
from src.D6_visualization import data, F


class D6Tests(unittest.TestCase):
    def test_snapshot(self):
        h = data("input_hashes")
        for f in [
            SOURCE,
            DATA,
            *M.glob("D5*"),
            *R.glob("D[1-5]*.*"),
            *(R / "grid_search").glob("*.*"),
        ]:
            r = h.loc[h.file == f.name].iloc[0]
            self.assertEqual(r.before, r.after)
            self.assertEqual(r.before, digest(f))
        self.assertTrue(data("test_set_validation").passed.all())
        self.assertEqual(len(data("model_loading_validation")), 7)

    def test_split(self):
        d = pd.read_csv(DATA)
        x = data("test_predictions")
        t = d[d.split == "train"]
        self.assertFalse(set(t.group_id) & set(x.group_id))
        self.assertEqual(d[d.split == "test"].row_id.tolist(), x.row_id.tolist())
        self.assertEqual(
            d[d.split == "test"][KEY].tolist(), x.actual_deal_label.tolist()
        )
        self.assertTrue(x.best_model_prediction.equals(x.gb_prediction))
        self.assertEqual(len(x), 194)
        self.assertEqual(x.actual_deal_label.value_counts()[C].tolist(), [56, 114, 24])

    def test_scores(self):
        x = data("test_predictions")
        for k in MODELS:
            pred = x[k.lower() + "_prediction"]
            self.assertTrue(pred.isin(C).all())
            mat = (
                pd.crosstab(x.actual_deal_label, pred)
                .reindex(index=C, columns=C, fill_value=0)
                .to_numpy()
            )
            np.testing.assert_array_equal(
                mat, data("confusion_matrices").query("model==@k")[C].values
            )
            np.testing.assert_allclose(
                mat / mat.sum(1)[:, None],
                data("normalized_confusion_matrices").query("model==@k")[C].values,
            )
            f = 2 * mat.diagonal() / (mat.sum(0) + mat.sum(1))
            row = data("test_model_comparison").query("model==@k").iloc[0]
            self.assertAlmostEqual(row.macro_f1, f.mean())
            self.assertAlmostEqual(row.accuracy, mat.trace() / len(x))
            self.assertAlmostEqual(row.macro_recall, row.balanced_accuracy)
            self.assertAlmostEqual(row.weighted_f1, np.average(f, weights=mat.sum(1)))
            np.testing.assert_allclose(
                f, data("per_class_metrics").query("model==@k")[C].values[0]
            )

    def test_errors(self):
        x = data("test_predictions")
        bad = x[x.actual_deal_label != x.best_model_prediction]
        self.assertEqual(
            bad.row_id.tolist(),
            data("best_model_misclassified_samples").row_id.tolist(),
        )
        self.assertEqual(data("error_type_summary").errors.sum(), len(bad))
        for name in [
            "brand_group",
            "car_age",
            "price_range",
            "mileage",
            "boundary_error",
        ]:
            df = data(name + "_analysis")
            self.assertEqual(df.samples.sum(), len(x))
            self.assertEqual(df.errors.sum(), len(bad))
        self.assertEqual(
            data("boundary_error_analysis").errors.tolist(), [13, 7, 14, 35]
        )
        self.assertEqual(
            data("error_severity_analysis").query("model=='GB'").opposite.item(), 4
        )
        ci = data("bootstrap_confidence_intervals")
        self.assertTrue(((ci.lower < ci.point) & (ci.point < ci.upper)).all())

    def test_inference_only(self):
        for f in [ROOT / "run_D6.py", *(ROOT / "src").glob("D6*.py")]:
            tree = ast.parse(f.read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr, ["fit", "fit_transform", "partial_fit", "set_params"]
                    )
                if isinstance(node, ast.Name):
                    self.assertNotEqual(node.id, "GridSearchCV")

    def test_outputs(self):
        for name in [
            "D6_baseline_comparison.csv",
            "D6_practical_interpretation.md",
            "D6_bootstrap_confidence_intervals.csv",
            "D6_confidence_intervals.png",
            "D6_test_model_comparison.png",
            "D6_per_class_f1_comparison.png",
            "D6_per_class_recall_comparison.png",
            "D6_best_model_confusion_matrix.png",
            "D6_best_model_normalized_confusion_matrix.png",
            "D6_KNN_confusion_matrix.png",
            "D6_DT_confusion_matrix.png",
            "D6_RF_confusion_matrix.png",
            "D6_GB_confusion_matrix.png",
            "D6_SVM_confusion_matrix.png",
            "D6_train_cv_test_comparison.png",
            "D6_error_type_distribution.png",
            "D6_error_severity_comparison.png",
            "D6_boundary_error_distribution.png",
            "D6_vehicle_subgroup_analysis.png",
            "D6_model_evaluation_report.md",
            "D6_test_set_validation.csv",
            "D6_test_class_distribution.csv",
            "D6_model_loading_validation.csv",
            "D6_test_predictions.csv",
            "D6_test_model_comparison.csv",
            "D6_prediction_efficiency.csv",
            "D6_per_class_metrics.csv",
            "D6_classification_reports.csv",
            "D6_best_model_classification_report.csv",
            "D6_confusion_matrices.csv",
            "D6_normalized_confusion_matrices.csv",
            "D6_confusion_matrix_analysis.md",
            "D6_generalisation_comparison.csv",
            "D6_generalisation_analysis.md",
            "D6_best_model_misclassified_samples.csv",
            "D6_error_type_summary.csv",
            "D6_error_severity_analysis.csv",
            "D6_boundary_error_analysis.csv",
            "D6_brand_group_analysis.csv",
            "D6_car_age_analysis.csv",
            "D6_mileage_analysis.csv",
            "D6_price_range_analysis.csv",
            "D6_unseen_category_analysis.csv",
            "D6_price_deviation_error_plot.png",
        ]:
            self.assertTrue(
                ((F if name.endswith(".png") else R) / name).is_file(), name
            )
        for f in R.glob("D6*.csv"):
            df = pd.read_csv(f)
            self.assertFalse(df.empty)
            self.assertTrue(df.dataset_status.eq("Provisional").all())
        for f in R.glob("D6*.md"):
            s = f.read_text(encoding="utf8")
            self.assertIn("Provisional", s)
            self.assertNotIn(chr(65533), s)
        for f in F.glob("D6*.png"):
            with Image.open(f) as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300, places=1)
                im.load()
                self.assertGreater(im.width, 1200)
