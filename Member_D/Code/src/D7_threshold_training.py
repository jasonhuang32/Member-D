"""Frozen D5 specification and threshold-specific evaluation."""

import sys, json, joblib, sklearn
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)
from src.D6_model_evaluation import (
    ROOT,
    DATA,
    SOURCE,
    R,
    M,
    C,
    STATUS,
    check,
    digest,
    config,
)
from src.D5_model_config import pipeline

sys.path.insert(0, str(ROOT / "src"))
from D2_label_generation import (
    deviation,
    generate_deal_label,
    boundary_tests,
    THRESHOLDS as T,
    COLORS,
)

sys.path.pop(0)
metrics = "accuracy macro_precision macro_recall macro_f1 weighted_f1 balanced_accuracy".split()
oldkeys = "accuracy precision_macro recall_macro f1_macro f1_weighted balanced_accuracy".split()


def save(name, rows):
    df = pd.DataFrame(rows)
    df.assign(dataset_status=STATUS).to_csv(R / f"D7_{name}.csv", index=False)
    return df


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf8")


def read(name):
    return pd.read_csv(R / (name + ".csv"), float_precision="round_trip")


def inputs():
    return {
        str(p.relative_to(ROOT.parent).as_posix()): digest(p)
        for p in [
            SOURCE,
            DATA,
            *[
                f
                for folder in [R, M, ROOT / "figures", ROOT / "src", ROOT / "tests"]
                for f in folder.rglob("*")
                if f.is_file() and "D7" not in f.name and f.suffix != ".pyc"
            ],
        ]
    }


def prepare():
    hist = read("D6_input_hashes").set_index("file")
    best = M / "D5_best_classifier.joblib"
    for f in [
        DATA,
        SOURCE,
        best,
        R / "D5_cv_fold_assignments.csv",
        R / "D5_classification_oof_predictions.csv",
        M / "D5_model_metadata.json",
    ]:
        check(hist.loc[f.name, "after"] == digest(f), f.name)
    d = pd.read_csv(DATA, float_precision="round_trip").set_index(
        "row_id", verify_integrity=True
    )
    src = (
        pd.read_csv(SOURCE, float_precision="round_trip")
        .set_index("row_id", verify_integrity=True)
        .sort_index()
    )
    pd.testing.assert_frame_equal(src, d.sort_index()[src.columns], check_exact=True)
    tr = d[d.split == "train"].copy()
    te = d[d.split == "test"].copy()
    folds = (
        read("D5_cv_fold_assignments")
        .set_index("row_id", verify_integrity=True)
        .loc[tr.index]
    )
    check(
        (len(d), len(tr), len(te)) == (968, 774, 194)
        and not set(tr.group_id) & set(te.group_id),
        "split",
    )
    check(
        folds.group_id.equals(tr.group_id)
        and folds.cv_fold.equals(tr.oof_fold)
        and set(folds.cv_fold) == set(range(1, 6))
        and folds.groupby("group_id").cv_fold.nunique().max() == 1,
        "groups",
    )
    boundary_tests()
    z = [deviation(a, b) for a, b in zip(d.actual_price, d.predicted_price)]
    np.testing.assert_allclose(
        list(map(float, z)), d.price_deviation, rtol=1e-13, atol=1e-15
    )
    dist = read("D2_threshold_distribution")
    rows = []
    for t in T:
        y = d[f"deal_label_{t}"]
        check(y.tolist() == [generate_deal_label(v, t / 100) for v in z], "labels")
        for k in range(1, 6):
            for part, mask in [
                ("fit", folds.cv_fold != k),
                ("validation", folds.cv_fold == k),
            ]:
                ids = folds.index[mask]
                counts = y.loc[ids].value_counts().reindex(C, fill_value=0)
                rows.append(
                    dict(
                        threshold=t,
                        fold=k,
                        part=part,
                        n=len(ids),
                        groups=folds.loc[ids].group_id.nunique(),
                        overlap=0,
                        **counts.to_dict(),
                    )
                )
        np.testing.assert_array_equal(
            y.value_counts()[C],
            dist.query("split=='all' and threshold_pct==@t")
            .set_index("label")
            .loc[C, "count"],
        )
    save("cv_fold_distribution", rows)
    meta = config(M / "D5_model_metadata.json")
    m = meta["models"][best.name]
    features = config(R / "D4_feature_sets.json")["feature_sets"]["A"]
    hp = config(R / "D5_best_hyperparameters.json")["GB"]
    check(
        m["dataset_hash"] == digest(DATA)
        and meta["best"] == "GB"
        and m["best_hyperparameters"] == hp
        and config(R / "D5_selected_feature_sets.json")["selected"]["GB"] == "A",
        "D5 config",
    )
    gb = joblib.load(best)
    check(
        features == m["input_features"] == list(gb.feature_names_in_)
        and set(features)
        == set(d.columns)
        - set(
            "predicted_price price_deviation group_id split oof_fold deal_label_10 deal_label_15 deal_label_20".split()
        )
        and not {"price", "log_price", "row_id"} & set(features),
        "features",
    )
    expected = pipeline("GB", "A")
    expected[-1].set_params(**hp)
    check(
        repr(expected) == repr(clone(gb))
        and sklearn.__version__ == m["software_versions"]["sklearn"],
        "pipeline",
    )
    spec = dict(
        dataset_status=STATUS,
        dataset_sha256=digest(DATA),
        source_sha256=digest(SOURCE),
        train=len(tr),
        test=len(te),
        threshold_percent=T,
        default=15,
        seed=42,
        algorithm="GradientBoostingClassifier",
        feature_set="A",
        features=features,
        parameters=gb[-1].get_params(),
        preprocessing=repr(gb[0]),
        cv="D5_cv_fold_assignments.csv, five grouped folds, mean and population SD",
        fold_sha256=digest(R / "D5_cv_fold_assignments.csv"),
        metrics=metrics,
        labels=C,
        zero_division=0,
        dummy="most_frequent",
        sklearn=sklearn.__version__,
        selection="D5 only. Reuse T15 OOF and test, fit T10 and T20. No tuning.",
    )
    path = R / "D7_experiment_config.json"
    if path.exists():
        check(config(path) == json.loads(json.dumps(spec)), "Frozen spec changed")
    else:
        write(path, spec)
    save(
        "data_leakage_validation",
        [
            dict(check=a, status="Passed", evidence=b)
            for a, b in [
                ("D6 hashes", digest(DATA)),
                ("Source prices, IDs and partition", "exact match"),
                ("Disjoint groups", "train/test and all folds"),
                ("D2 decimals and boundaries", "all labels and distributions match"),
                ("Feature whitelist", features),
                (
                    "Fold-local transforms",
                    "fresh cloned D5 pipeline per fit, archived T15 GB",
                ),
                ("D5 configuration", hp),
            ]
        ]
        + [
            dict(
                check="Member C upstream isolation",
                status="Requires confirmation",
                evidence="Fixed OOF labels, no end-to-end nesting",
            )
        ],
    )
    return d, tr, te, folds.cv_fold, gb, spec


def score(y, p):
    r = classification_report(y, p, labels=C, zero_division=0, output_dict=True)
    a = r["macro avg"]
    return (
        dict(
            zip(
                metrics,
                [
                    np.mean(y == p),
                    a["precision"],
                    a["recall"],
                    a["f1-score"],
                    r["weighted avg"]["f1-score"],
                    balanced_accuracy_score(y, p),
                ],
            )
        ),
        r,
    )


def train():
    d, tr, te, fold, gb, spec = prepare()
    X, Z = tr[spec["features"]], te[spec["features"]]
    o = (
        read("D5_classification_oof_predictions")
        .set_index("row_id", verify_integrity=True)
        .loc[X.index]
    )
    h = (
        read("D6_test_predictions")
        .set_index("row_id", verify_integrity=True)
        .loc[Z.index]
    )
    check(
        o.cv_fold.equals(fold)
        and o.actual_deal_label.equals(tr.deal_label_15)
        and h.actual_deal_label.equals(te.deal_label_15),
        "T15 IDs",
    )
    out = te[
        "group_id actual_price predicted_price price_deviation split deal_label_10 deal_label_15 deal_label_20".split()
    ].copy()
    folds, tests, reports, models = [], [], [], {}
    for t in T:
        key = f"deal_label_{t}"
        for name, base in [("GB", gb), ("Dummy", pipeline("Dummy", "A"))]:
            reuse = t == 15 and name == "GB"
            col = name.lower() + "_prediction"
            for k in range(1, 6):
                v = fold == k
                p = (
                    o.loc[v, col].values
                    if reuse
                    else clone(base).fit(X[~v], tr.loc[~v, key]).predict(X[v])
                )
                if t == 15:
                    np.testing.assert_array_equal(p, o.loc[v, col])
                folds.append(
                    dict(threshold=t, model=name, fold=k, **score(tr.loc[v, key], p)[0])
                )
            model = base if reuse else clone(base).fit(X, tr[key])
            p = model.predict(Z)
            if name == "GB":
                path = M / (
                    "D5_best_classifier.joblib"
                    if reuse
                    else f"D7_classifier_threshold_{t}.joblib"
                )
                if not reuse:
                    joblib.dump(model, path)
                np.testing.assert_array_equal(joblib.load(path).predict(Z), p)
                models[t] = dict(
                    target=key,
                    threshold=t / 100,
                    path="models/" + path.name,
                    sha256=digest(path),
                    reload_verified=True,
                )
            if t == 15:
                np.testing.assert_array_equal(p, h[col])
                if reuse:
                    np.testing.assert_array_equal(p, h.best_model_prediction)
                p = h[col].values
            check(set(p) <= set(C), "invalid predictions")
            out[
                ("prediction_threshold_" if name == "GB" else "dummy_prediction_")
                + str(t)
            ] = p
            s, r = score(te[key], p)
            tests.append(dict(threshold=t, model=name, **s))
            for label, val in r.items():
                if isinstance(val, dict):
                    reports.append(dict(threshold=t, model=name, label=label, **val))
    write(M / "D7_threshold_model_metadata.json", dict(**spec, models=models))
    f = save("cv_fold_results", folds)
    g = f.groupby(["threshold", "model"], sort=False)[metrics]
    cv = save(
        "cv_results", g.mean().join(g.std(ddof=0).add_suffix("_std")).reset_index()
    )
    test = save("test_results", tests)
    for name, old in [("GB", "model_comparison"), ("Dummy", "baseline_results")]:
        a = read("D5_" + old).set_index("model").loc[name]
        np.testing.assert_allclose(
            cv.query("threshold==15 and model==@name")[metrics].values[0],
            a[["cv_" + i for i in oldkeys]].astype(float),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            test.query("threshold==15 and model==@name")[metrics].values[0],
            read("D6_test_model_comparison")
            .set_index("model")
            .loc[name, metrics]
            .astype(float),
            atol=1e-12,
        )
    rep = save("classification_reports", reports)
    save("per_class_metrics", rep[rep.label.isin(C) & (rep.model == "GB")])
    save("threshold_test_predictions", out.reset_index())
    both = (
        cv.set_index(["threshold", "model"])
        .add_prefix("cv_")
        .join(test.set_index(["threshold", "model"]).add_prefix("test_"))
    )
    b = both.xs("Dummy", level=1)
    a = both.xs("GB", level=1)
    save("dummy_baseline_comparison", b.reset_index())
    save(
        "model_vs_baseline",
        (a - b).filter(regex="^(cv|test)_(?!.*_std)").add_suffix("_gain").reset_index(),
    )
    save(
        "generalisation_comparison",
        a[["cv_macro_f1", "test_macro_f1"]]
        .assign(gap=a.cv_macro_f1 - a.test_macro_f1)
        .reset_index(),
    )
    return d, out, a, b
