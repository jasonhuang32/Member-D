from src.D6_visualization import data
from src.D6_model_evaluation import R, C, digest, check


def table(name, cols=None, query=None):
    df = data(name)
    if query:
        df = df.query(query)
    if cols:
        df = df[cols.split()]
    return df.fillna("—").to_markdown(index=False, floatfmt=".4f")


def write(name, body):
    (R / f"D6_{name}.md").write_text(body.strip() + "\n", encoding="utf8")


def report():
    check(
        digest(R / "D6_test_predictions.csv")
        == "6ec424494e11f811ab40b791c55f43271b5cfb28c1e79a08099a1100984e3b43",
        "Review narrative for changed prediction snapshot",
    )
    matrix = table(
        "confusion_matrices", "reference Underpriced Fair Overpriced", "model=='GB'"
    )
    confusion = f"""Rows are reference labels and columns are predictions. Fair had the highest recall and Overpriced the lowest. Fair accounted for 115 predictions versus 114 references. This close total hides 33 incoming errors and 32 outgoing errors.

{matrix}

The most confused pair was Underpriced and Fair (34 swaps), followed by Fair and Overpriced (31). Of 56 potential bargains, 22 looked ordinary to GB. Of 24 high-price references, 11 looked ordinary and two even looked cheap. In the other direction, two low-price listings received high-price warnings. These reversals could misdirect a buyer in either direction."""
    general = f"""All scores below are macro F1. Training is the mean of the five in-fold training scores. CV averages validation folds equally. Pooled OOF scores all held-out training predictions together. No full-training score is inferred. Gaps subtract CV from training and test from CV.

{table('generalisation_comparison')}

Every learned model has a training gap above 0.30. KNN fits its training folds perfectly yet has the largest gap (0.5777). GB also shows overfitting risk (0.3791), even though its test score is within 0.003 of CV. RF lost 0.0076 from CV to test. SVM gained 0.0590. The smaller test sample, different vehicle mix, sampling variation and fewer Overpriced records proportionally (12.4% versus 21.2% in training) could contribute. These gains do not establish stronger market generalisation. None of the learned models shows uniformly low scores close to Dummy across all stages, so clear underfitting is not evident."""
    practical = """When Member C's estimate is available, the app can display the estimate, asking price, deviation and applicable band. Reapplying the same rule reproduces the reference by construction. Counting that agreement as independent market accuracy would be circular.

GB can approximate the category from vehicle information and the asking price without receiving the estimate. The experiment measures what survives that omission and exposes the cost of false alerts. Only 11 of its 33 high-price warnings match the reference. A buyer should check comparable listings and condition before acting. Both approaches inherit the regression model's errors. This evaluation leaves the app design unchanged."""
    write(
        "confusion_matrix_analysis",
        "# Provisional | GB decision errors\n\n"
        + confusion
        + "\n\n## All models, row fractions\n\n"
        + table("normalized_confusion_matrices"),
    )
    write(
        "generalisation_analysis",
        "# Provisional | Generalisation\n\n"
        + general
        + "\n\n## Selection context\n\nGB led SVM by 0.0024 on CV. Selection and validation used the same folds. A future comparison needs fresh groups with selection nested inside training.",
    )
    write(
        "practical_interpretation",
        "# Provisional | Deal Checker\n\n"
        + practical
        + "\n\n## Buyer-facing risks\n\n"
        + table("error_type_summary"),
    )
    write(
        "model_evaluation_report",
        f"""# Deal Checker | Independent test evaluation

**AIT201 · HUANG BOWEN · AIT2509019 · Member D · D6 · Provisional**

GB matched 125 of 194 reference labels. Its macro F1 of 0.5765 closely tracks CV. The main practical weakness is the high-price alert, with 22 false alerts and 13 missed cases.

## 1. Evaluation Objective

Estimate performance on held-out listings, measure class-specific reliability, compare CV with test scores, locate errors and assess practical use. All findings concern the fixed ±15% reference.

## 2. Independent Test Dataset

The original 968 rows comprise 774 training listings and 194 test listings in 187 test groups. Member C's export matched on all six fields by row ID. No row or group crossed the split. Test cells were complete and the D2 check found zero label discrepancies. D5 restricted tuning to training rows and its OOF IDs exactly match those rows. The earlier integrity and encoding checks exposed test structure. The upstream regression process still needs verification.

{table('test_class_distribution')}

## 3. Evaluation Methodology

Deviation equals (asking price − estimated price) / estimated price. Values below −15% are Underpriced, above +15% Overpriced and both endpoints Fair. All seven saved pipelines loaded. The selected copy and GB are byte-identical. Dummy, RF and GB use A (13 fields). KNN, DT and SVM use B (12 fields). Feature order, types, parameters and D5 data hashes were checked. Each fitted pipeline predicted the same rows without refitting, search or changes to class weights. Neither deviation nor estimated price entered the predictors.

Macro F1 gives each class equal weight. Undefined ratios are zero. Balanced accuracy equals macro recall here. Timing in D6_prediction_efficiency.csv covers one predict call per batch in the same process, excluding disk loading. Hardware, caches and scheduling affect those numbers.

## 4. Overall Classification Performance

{table('test_model_comparison')}

DT and Dummy tied on accuracy but DT recovered 34 low and 14 high references. KNN had lower accuracy than Dummy while improving macro F1. SVM had the highest test accuracy and macro F1. GB remains the CV choice.

## 5. Per-class Classification Performance

{table('classification_reports',query="label in ['Underpriced','Fair','Overpriced']")}

GB recovered 32 of 56 low-price references. Of its 46 low-price flags, 14 were false. Fair was the most reliable class by F1 for every model. Dummy only predicted Fair. RF recovered the most high-price references (16), at the cost of 36 false warnings. Even SVM achieved only 0.4667 F1 on Overpriced. With 24 references, one hit changes recall by 4.17 percentage points. Small counts also make precision and F1 sensitive to individual decisions.

## 6. Confusion Matrix Analysis

{confusion}

## 7. Generalisation and Overfitting

{general}

## 8. Baseline Comparison

{table('baseline_comparison')}

GB gained 11 correct decisions, or 5.67 percentage points of accuracy (9.65% relative). Its 0.3298 absolute macro F1 gain corresponds to 133.64% relative. Relative change is undefined for a zero baseline. Dummy avoids reversals by never predicting either extreme.

## 9. Error Analysis

{table('error_type_summary')}

Of 69 mismatches, 65 were adjacent (33.51% of all listings) and four reversed direction (2.06%). Underpriced to Fair alone accounts for 31.88% of errors. Severity uses ordinal distance 0, 1 or 2 and does not influence selection. D6_best_model_misclassified_samples.csv retains each case by ID.

## 10. Classification Boundary Analysis

Distance is the smaller absolute difference from −15% or +15%, expressed in percentage points. Prespecified bins are [0,2], (2,5], (5,10] and above 10.

{table('boundary_error_analysis','group samples correct errors accuracy error_rate opposite')}

Risk peaked within two points but fell to 24.14% in the next bin. The pattern is non-monotonic. The first two bins contain 20 of 69 errors. The largest bin alone contains 35, including three reversals. Close calls explain only part of the problem. The first bin contains just 22 observations. No band changed.

## 11. Vehicle Subgroup Analysis

Member B supplied brand groups. Other ranges use training tertiles with ties assigned to the lower interval. Macro F1 requires all three reference classes and at least ten records. Smaller groups have insufficient support. Differences are descriptive and can reflect different class mixes.

### Brand

{table('brand_group_analysis','group samples errors error_rate macro_f1 support')}

European listings had 28 errors in 71 versus 30 in 93 Japanese listings. The Korean group has six errors but just 11 observations. American and Other have too few for comparisons.

### Age, mileage and asking price

{table('car_age_analysis','group samples errors error_rate macro_f1 cutoffs')}

{table('mileage_analysis','group samples errors error_rate macro_f1 cutoffs')}

{table('price_range_analysis','group samples errors error_rate macro_f1 cutoffs')}

Errors were more frequent for vehicles aged at most seven years, mileage up to 72,500 and the top asking-price band. The top price band contains 16 high-price references versus two in the lowest. This imbalance complicates interpretation.

### Category coverage

{table('unseen_category_analysis','feature group samples distinct_values errors error_rate support')}

Unknown levels generated no runtime failures. Ignoring a new level leaves its one-hot block empty. The 20 rows with 19 unfamiliar model names had 50% errors versus 33.91% for familiar names. This difference cannot isolate an encoding effect. Only three rows had unseen brands.

## 12. Practical Interpretation

{practical}

## 13. Limitations

The sample is small and imbalanced. Unfamiliar brands and models, changing market conditions and the difference between advertised and transaction prices limit transfer. Regression errors can move labels across boundaries. Regression OOF targets and classifier folds may share information across stages. D5 reused selection folds. These labels lack expert validation.

Member B should resolve three extra duplicate rows, 25 model-name discrepancies, one missing model in cars_features and the 2024/2026 age and annual mileage conventions. Member C should document the training source hash, index and group construction, grouped OOF exclusion, fold-local preprocessing, holdout isolation and exclusion of price proxies.

{table('bootstrap_confidence_intervals')}

Each replicate sampled 187 group IDs with replacement, retaining all their rows with multiplicity. The 2.5th and 97.5th percentiles describe uncertainty conditional on fixed GB predictions. All three labels stay in the macro average with zero for undefined scores. No replicate lacked a class. These intervals do not test model differences or include retraining uncertainty.

## 14. Conclusion

GB retained its CV performance but missed more than half the high-price cases. Risk was elevated very near a boundary and among unseen models. SVM led this particular test split. Switching to it on these results would reuse the holdout for selection. GB remains fixed for the provisional experiment.

## 15. Readiness for Task D7

Ready for provisional sensitivity analysis only. Keep the original partition and do not optimise thresholds on these exposed test scores. Resolve the source audit and rerun affected stages if inputs change before final claims. D6 ends here.
""",
    )
