"""Interpretation tied to the frozen provisional snapshot."""

from src.D7_threshold_training import R, read, check


def report():
    def table(file, columns="", query=None):
        d = read("D7_" + file).drop(columns="dataset_status")
        if query:
            d = d.query(query)
        if columns:
            d = d[columns.split()]
        return d.rename(columns=lambda s: s.replace("_", " ")).to_markdown(
            index=False, floatfmt=".4f"
        )

    check(
        read("D7_error_severity_comparison").correct.tolist() == [119, 125, 141],
        "Review narrative for changed predictions",
    )
    trade = """**±10% suits a broad screen.** The rule flags 589 of 968 listings. It picks up smaller discrepancies and gives the most even support. The classifier recovered 24 of 34 high-price cases, but only 24 of its 49 high-price alerts matched the rule. Modest valuation errors or ordinary price variation could trigger an alert. Inspect comparable vehicles before acting.

**±15% remains the project default.** The rule flags 449 listings. Mean CV Macro F1 was highest here, only 0.0089 above T10 and well within the scale of fold variation. The model caught 32 of 56 low-price cases and 11 of 24 high-price cases. Of 33 high-price alerts, 22 were false against this reference. This intermediate tolerance retains more alerts than T20 and avoids flagging the 140 cases in the first transition band. It is a project convention, with weak high-price precision.

**±20% suits a screen for large discrepancies.** Only 333 listings fall outside the band. This reduces sensitivity to modest fluctuations, at the cost of ignoring 116 listings flagged by T15. Fair accounts for 136 of 194 test labels. Predicting Fair throughout already gets 70.10% accuracy. GB adds five correct decisions on balance and misses 15 of the 20 high-price cases. The accuracy lead offers little evidence for switching defaults.

Keep the model and default fixed. Measuring the cost of missed warnings versus false alerts requires user decision data and independent valuations. None were available."""
    (R / "D7_threshold_tradeoff_analysis.md").write_text(
        "# Pricing tolerance choices | Provisional\n\n"
        + trade
        + "\n\n"
        + table(
            "threshold_summary",
            "threshold ratio cv_macro_f1 test_macro_f1 test_macro_f1_gain Overpriced_recall Overpriced_support",
        )
        + "\n",
        encoding="utf8",
    )
    text = f"""# Deal Checker | Threshold sensitivity

**AIT201 • Member D • HUANG BOWEN • AIT2509019 • D7 • Provisional**

The widest tolerance produced the highest test accuracy, yet caught only one in four high-price cases. The narrowest tolerance gave the highest test Macro F1. Retain the prespecified ±15% default while the upstream data remain under review.

## 1. Objective

Measure how pricing tolerance changes class balance, predictive performance, recognition of both price extremes and stability for individual listings. Use those observations to explain when each tolerance might be useful. All performance measures quantify agreement with generated labels.

## 2. Threshold Definition

For listing price A and Member C estimate P, deviation is (A − P) / P. Below −t is Underpriced, above +t is Overpriced and both endpoints belong to Fair. D2 decimal arithmetic reproduced all labels. For illustration, an estimate of RM 50,000 gives inclusive Fair ranges of RM 45,000–55,000, RM 42,500–57,500 and RM 40,000–60,000 respectively. Threshold entries in tables are percentages.

## 3. Experimental Design

The frozen configuration holds the 968 records, Member C predictions, 774/194 split and five D5 group folds constant. No group crossed a partition. Minimum validation class sizes were 33, 28 and 20. The only target change was the tolerance. No search or regression refit occurred.

D5 selected Gradient Boosting with 200 stages, depth 3, learning rate 0.1, subsample 0.8 and seed 42. Set A contains year, car age, engine size, mileage, mileage per year and actual listing price (median imputation, no scaling), plus brand, model, gear type, state, brand group, region and body type (mode imputation and one-hot encoding with unknown levels ignored). The buyer can observe listing price. Estimates, deviations, identifiers, partitions, labels and price proxies were excluded.

For T10 and T20, each training fold fitted its own cloned pipeline. Full training refits produced the test predictions. T15 reused D5 out-of-fold predictions and the saved pipeline. Its predictions matched D6 row by row. All six aggregate scores matched the archived CV and test results. Each majority baseline was fitted separately per fold and on training data only. The D6 holdout had already been examined, so these are descriptive comparisons under a frozen design.

## 4. Class Distribution Analysis

{table('class_distribution','threshold Underpriced Fair Overpriced total Underpriced_pct Fair_pct Overpriced_pct')}

{table('split_class_distribution','threshold split Underpriced Fair Overpriced total ratio')}

Fair gained 256 listings from T10 to T20, including 154 previously low and 102 previously high. Both partitions follow the same direction.

![Class counts](../figures/D7_class_distribution_comparison.png)

## 5. Class Imbalance Analysis

The largest-to-smallest class ratio rose from 1.58 to 2.76 to 4.60 overall. Test imbalance reached 6.80 at T20. A more even distribution helps compare classes but cannot validate market values.

## 6. Cross-validation Performance

{table('cv_results','threshold accuracy accuracy_std macro_precision macro_recall macro_f1 macro_f1_std weighted_f1 balanced_accuracy',"model=='GB'")}

Scores are unweighted fold means with population SD, separate from pooled out-of-fold scores. The order is Underpriced, Fair, Overpriced throughout. Undefined precision, recall and F1 receive zero. T20 had the smallest Macro F1 SD and lowest mean. Consistency alone does not imply better recognition.

## 7. Independent Test Performance

{table('test_results',query="model=='GB'")}

{table('generalisation_comparison')}

The gap subtracts test Macro F1 from CV Macro F1. T15 showed the smallest absolute difference. T20 exceeded its CV estimate by 0.0743 on this split. Different class mixes and small supports limit how far this result generalises.

## 8. Per-class Performance

{table('per_class_metrics')}

Fair precision and recall increased together. Low-price precision declined while recall dipped at T15 and partially recovered at T20. High-price precision fell from 0.490 to 0.313 and recall from 0.706 to 0.250. With 20 high-price cases at T20, one additional correct prediction changes recall by five percentage points. Lines connect only the three evaluated settings.

![Recall by class](../figures/D7_per_class_recall_comparison.png)

## 9. Confusion Matrix Analysis

{table('error_severity_comparison')}

Rows are references and columns are predictions. Adjacent errors cross one class boundary. Opposite errors cross two. Low to Fair was the largest error at T10 and T15 (23 and 22). High to Fair led at T20 (15). Low to high errors fell from 4 to 2 to 0 and high to low from 3 to 2 to 0. Predicted Fair counts differed from reference counts by −8, +1 and +5. The near match at T15 conceals errors in both directions.

![Row percentages](../figures/D7_normalized_confusion_matrix_comparison.png)

## 10. Baseline Comparison

{table('threshold_summary','threshold dummy_cv_accuracy dummy_cv_macro_f1 cv_macro_f1_gain dummy_test_accuracy dummy_test_macro_f1 test_macro_f1_gain')}

GB beat its corresponding training-majority baseline on both accuracy and Macro F1 at every tolerance. Test accuracy gains narrowed from 17.53 to 5.67 to 2.58 percentage points. The baseline rose faster than GB as Fair became more common. Macro F1 gives each class equal weight and reveals the loss in high-price recognition.

## 11. Label Transition and Stability

{table('label_transition_summary')}

{table('threshold_stability_summary')}

All changes moved into Fair. The first band (10%, 15%] in absolute deviation contributed 88 low and 52 high listings. The second (15%, 20%] contributed 66 low and 50 high listings. The 379 within 10% and 333 beyond 20% were stable.

Among test listings, 48 of 143 with stable references changed predictions, while 28 of 51 with changing references kept one prediction. Eight listings left Fair or switched extremes as tolerance widened. Separate fits impose no monotonicity constraint. All raw predictions were retained.

![Stability](../figures/D7_vehicle_threshold_stability.png)

## 12. Practical Trade-offs

{trade}

## 13. Limitations

Each threshold changes the target. Comparing accuracy or F1 across targets cannot isolate a change in model quality. T15 training CV determined the shared parameters, so the alternatives have no independent tuning or global optimality claim. Fixed regression OOF references can link stages across folds. This design lacks strict end-to-end nested CV. Regression errors propagate to every target. Asking prices differ from realised sales and no independent expert labels validate these classes. Sparse minority support and a single exposed test partition add uncertainty.

Member B still needs to reconcile three extra duplicate rows, 25 model-name discrepancies, one missing model and the 2024/2026 age and annual mileage conventions. Member C needs to document training file hash, indexing, group construction, grouped OOF exclusion, fold-local preprocessing, holdout isolation and price-proxy exclusion.

## 14. Conclusion

RQ1: widening the band raised Fair from 39.15% to 65.60%. RQ2: T15 led CV Macro F1, T10 led test Macro F1 and T20 led accuracy with the smallest gain over baseline. RQ3: low-price F1 varied less than high-price F1, which more than halved. RQ4: 26.45% of references changed overall and 36.60% of test predictions changed. RQ5: keep ±15% as an intermediate project tolerance. No market-optimal threshold can be inferred.

## 15. Readiness for Task D8

The classification experiments are complete for provisional integration checks. The existing D5 T15 pipeline remains the candidate for Member E. Resolve the source questions and repeat affected stages if inputs change before final delivery. No model delivery or application change was made.
"""
    (R / "D7_threshold_sensitivity_report.md").write_text(text, encoding="utf8")
