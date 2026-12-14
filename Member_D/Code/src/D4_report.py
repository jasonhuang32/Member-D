"""Build the English report from the current D4 audit."""
import pandas as pd
import sklearn
from PIL import Image
from . import D4_feature_analysis as f
from . import D4_preprocessing as p


def report(d,t,v,corr,folds):
    def read(name):
        return pd.read_csv(f.OUT/f'D4_{name}.csv')

    def write(name,body):
        (f.OUT/f'D4_{name}.md').write_text(body,encoding='utf8')

    figures = sorted(f.FIG.glob('D4_*.png'))
    p.require(len(figures)==5,'Expected five figures')
    for path in figures:
        with Image.open(path) as im:
            p.require(min(im.info['dpi'])>299,'Check resolution')
            im.verify()
    counts = pd.DataFrame(folds)
    mins = counts.groupby('threshold_pct')[p.LABELS].min().min(axis=1)
    cv = f"""PredefinedSplit reuses the five positive OOF identifiers in training-row order. Each group stays in a single fold. Validation folds contain {counts.validation_rows.min()}–{counts.validation_rows.max()} listings. The smallest class counts across validation folds are {mins[10]}, {mins[15]} and {mins[20]} at ±10%, ±15% and ±20%. Each class is represented, though a small class will make its recall sensitive to individual errors.

These folds preserve traceability. If a later revision loses adequate class coverage, consider StratifiedGroupKFold with five splits, shuffling and seed 42 in a compatible environment. Recheck group separation before use. No new partition was generated.

This design evaluates classification against fixed pseudo-labels. A regression fit that produced a classifier training label may have used vehicles from the classifier validation fold. Group separation within classification cannot rule out this cross-stage dependence. Strict nested validation would require Member C to regenerate training labels inside each outer training partition and predict the outer validation vehicles separately."""
    write('cv_strategy',f'# D4 group validation | {f.STATUS}\n\n'+cv)
    n = t.deal_label_15.value_counts()
    safety = f"""Only the D3 candidate allowlist can enter the transformer. Keep the original split and use the training rows in their original order. Pass a fresh preprocessor and classifier together in one Pipeline to any future cross-validation search. Never submit a matrix transformed using all training rows to a fold search. Fit statistics and category vocabularies inside each fitting fold. Reserve test data for integrity checks and transform compatibility until selection is complete.

At ±15%, training contains {n.Underpriced} Underpriced, {n.Fair} Fair and {n.Overpriced} Overpriced listings. The majority-to-minority ratio is {n.max()/n.min():.2f}. For D5 consider macro F1 and per-class recall, plus balanced weights where supported. Any course-approved resampling belongs inside training folds only. D4 performed no resampling, classifier fitting, tuning or test scoring.

Member C still needs to document the training file hash, index and group logic, grouped OOF exclusion, fold-local preprocessing, test isolation and exclusion of price proxies. A successful D4 audit cannot verify these upstream steps."""
    write('data_leakage_report',f'# D4 leakage audit | {f.STATUS}\n\n'+safety+'\n\n'+cv)
    enc = read('encoding_summary').set_index('feature')
    m = enc.loc['model']
    s = read('scaling_summary').query("mode=='scaled'")
    shapes = read('preprocessed_shapes').query("mode=='scaled'")
    table = '\n'.join(f'| {r.feature_set} | {r.raw} | {r.one_hot} | {r.train_shape} | {r.test_shape} |'
                      for r in shapes.itertuples())
    val = read('preprocessing_validation').iloc[0]
    pairs = str(val.identical_columns).split(' | ') if pd.notna(val.identical_columns) else []
    nums = read('numerical_feature_summary').set_index('feature')
    highest = t.loc[t.actual_price.idxmax()]
    images = '\n\n'.join(f'![{path.stem[3:].replace("_"," ")}](../figures/{path.name})' for path in figures)
    write('preprocessing_report',f"""# AIT201 · D4 Feature selection and preprocessing

**{f.STATUS.upper()}** | HUANG BOWEN · AIT2509019 | Deal Checker

## 1. Objective

Prepare inputs for predicting Underpriced, Fair or Overpriced from vehicle characteristics and an asking price. The rule-based checker compares (asking price − predicted price) / predicted price with ±15%. The classifier will learn those pseudo-labels without seeing the regression output. They measure agreement with an estimated reference price and have no independent expert valuation.

## 2. Input Dataset

{d.attrs['source']} contains {len(d)} rows and {len(d.columns)} fields. D3 joined Member B's cars_final attributes to Member C's predictions by zero-based position. D4 rechecked D2 counts and D3 validation. D4_split_validation.csv records source availability and alignment checks. Preserve all listings pending source review.

## 3. Feature Selection

Numerical inputs include {', '.join(p.NUM)}. Nominal inputs include {', '.join(p.CAT)}. The asking price is available at inference. Exclude predicted_price and price_deviation because they construct the target. Exclude all three deal_label fields from inputs. Use deal_label_15 by default and reserve the other two for later work. Keep row_id, split, oof_fold and group_id for tracking. Neither price nor log_price occurs in D3. Both would repeat asking-price information.

## 4. Feature Redundancy Analysis

Across all training rows, car_age equals 2024 minus year (r = {corr.loc['year','car_age']:.3f}). Keeping both doubles the contribution of age to squared standardized distance. Annual mileage equals mileage divided by age floored at one (r with mileage = {corr.loc['mileage','mileage_per_year']:.3f}). This ratio captures intensity of use. Each brand maps to one brand group and each state to one region. These broader levels can pool information across finer categories, so retain both levels for comparison.

Asking-price correlations with year, age, engine size, mileage and annual mileage are {', '.join(f'{x:.3f}' for x in corr.actual_price.iloc[:-1])}, respectively. No automatic correlation filter was used.

Training screening flagged {nums.loc['actual_price','extreme_count']} prices, {nums.loc['engine_size','extreme_count']} engine sizes and {nums.loc['mileage_per_year','extreme_count']} annual mileages outside the outer three-IQR fences. The highest asking price was RM {highest.actual_price:,.0f} for a {int(highest.year)} {highest.model} with {highest.mileage:,.0f} km. A low-mileage luxury listing is plausible, but its exact trim and price need source confirmation. Large engines and high annual use are possible. No row was removed. D4_numerical_feature_summary.csv flags absolute skew above one and a modal share of at least 99%.

## 5. Feature Set Design

A retains all candidates. B removes year alone. C also drops actual_price to isolate vehicle information. C cannot distinguish two offers for the same vehicle. No performance ranking is available.

## 6. Data Partitioning

Member C's split gives {len(t)} training rows in {t.group_id.nunique()} groups and {len(v)} test rows in {v.group_id.nunique()} groups. Neither IDs nor groups overlap. Preserving this split keeps regression training vehicles out of the designated holdout, subject to C's run records.

## 7. Missing Value Handling

D3 contains {d.isna().sum().sum()} missing cells. Median and most-frequent imputers provide numerical and nominal fallbacks for future inputs. Each fit uses its training partition only.

## 8. Categorical Feature Encoding

One-hot encoding avoids imposing a numerical order. The model field has {m.original_unique} levels overall and {m.train_unique} training levels. Of these, {m.rare} occur fewer than five times. Five is a descriptive flag for sparse support. More than 50 levels flags high cardinality. Neither flag changes encoding. There are {m.unseen} unseen models across {m.unseen_rows} test rows and {enc.loc['brand','unseen']} unseen brands. An unknown value yields zeros in its own block. No levels were pooled. A's training matrix is {read('preprocessing_comparison').iloc[0].train_zero_fraction:.2%} zero.

## 9. Numerical Feature Scaling

For KNN and SVM use (x − training mean) / training population SD on numerical columns alone. One-hot indicators remain binary. Multiple related indicators can add distance weight. No reweighting was applied. Trees split on ordered values, so decision trees, random forests and gradient boosting use unscaled inputs.

The installed scikit-learn {sklearn.__version__} sparse input checks support CSR for KNN and SVM, CSC conversion for tree and forest fitting, and CSR or CSC for gradient boosting. Sparse KNN uses brute-force search. Array checks covered these formats without fitting a classifier. For a future dense-only estimator, insert a per-fold conversion after checking rows × columns × bytes per entry.

## 10. Cross-Validation Strategy

{cv}

## 11. Data Leakage Prevention

{safety}

## 12. Validation Results

Both modes produced the same dimensions. These are diagnostic fits on all training rows. Fold-specific widths may differ.

| Set | Inputs | Indicators | Train | Test |
|---|---:|---:|---|---|
{table}

All six configurations returned finite numeric CSR matrices with unique, aligned names. Maximum absolute standardized mean was {s.output_mean.abs().max():.3g}. Maximum absolute deviation of population SD from one was {(s.output_std-1).abs().max():.3g}. No test normalization constraint was imposed.

Four unit tests covered forbidden fields, label selection, unknown categories and fold-local statistics across six configurations. Two runs matched on row order, feature sets, folds, names, shapes, matrix hashes and diagnostic tables.

Training contained {len(pairs)} groups of identical indicator columns with distinct names. For example, {pairs[0] if pairs else 'none observed'}. These coincidences reflect the observed sample. They can amplify distance and do not establish universal equivalence. Test-only constant indicators reflect absent training levels. See D4_preprocessing_validation.csv for review. No column was dropped based on holdout values.

## 13. Limitations

D1 recorded three repeated rows beyond first occurrences in cars_final. The two B versions differ on 25 model strings and use 2024 versus 2026 for age and annual mileage. Confirm the intended names, duplicate policy and reference year with B. Review C's training provenance before interpreting downstream results.

## 14. Readiness for Task D5

Preprocessing is ready for provisional development. Formal experiments still require upstream confirmation and revalidation after any data revision. Start from raw rows and create fresh transformers for every search. D5 remains unstarted.

## Training figures

{images}
""")
    external = 'Unavailable' in read('split_validation').passed.astype(str).tolist()
    checklist = [
        ('D1-D3 outputs inspected','Checked','D1 issues, D2 counts and D3 checks'),
        ('Dataset status confirmed',f.STATUS,d.attrs['source']),
        ('Candidate features identified','Pass','D3 allowlist matched'),
        ('Forbidden fields excluded','Pass','Rejection test'),
        ('Redundancy analysed','Reviewed',f'{len(pairs)} coincident indicator groups retained'),
        ('Feature sets defined','Pass','A, B and C'),
        ('Original partition preserved','D3 only' if external else 'Pass','See split validation'),
        ('Group overlap checked','Pass','Zero shared groups'),
        ('Cross-validation prepared','Pass','Five predefined folds'),
        ('Missing value handling','Pass','Median and mode checked against training folds'),
        ('One-hot encoding','Pass','Vocabulary checked within folds'),
        ('StandardScaler','Pass','Population SD and mean checked'),
        ('Scaled preprocessing','Pass','Three sets'),
        ('Unscaled preprocessing','Pass','Three sets'),
        ('Unknown categories','Pass','Separate software samples'),
        ('Leakage checks','Local pass','C provenance pending'),
        ('Preprocessing validation','Pass with review','Finite values and aligned names. See coincident columns.'),
        ('Reproducibility','Pass',str(len(read('reproducibility_check')))+' comparisons'),
        ('English report','Generated','Sections 1 through 14'),
        ('Figures','Pass','Five PNGs verified at 300 DPI'),
        ('No classifier training','Confirmed','Only transformers fitted'),
        ('D5 readiness','Conditional','Development only pending B and C review')]
    with (f.OUT/'D4_preprocessing_report.md').open('a',encoding='utf8') as out:
        out.write('\n## Acceptance checklist\n\n| Criterion | Status | Evidence |\n|---|---|---|\n')
        for row in checklist:
            out.write('| '+' | '.join(row)+' |\n')
