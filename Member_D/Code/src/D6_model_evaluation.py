from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.utils.validation import check_is_fitted
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
M = ROOT / "models"
DATA = ROOT / "data/deal_classification_dataset_provisional.csv"
SOURCE = ROOT.parent / "price_predictions.csv"
C = ["Underpriced", "Fair", "Overpriced"]
KEY = "deal_label_15"
MODELS = ["Dummy", "KNN", "DT", "RF", "GB", "SVM"]
BEST = "GB"
STATUS = "Provisional"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(name, rows):
    df = pd.DataFrame(rows)
    df.assign(dataset_status=STATUS).to_csv(R / f"D6_{name}.csv", index=False)
    return df


def read(name):
    return pd.read_csv(R / f"D5_{name}.csv").set_index("model")


def config(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def validate():
    d = pd.read_csv(DATA)
    t = d[d.split == "train"].copy()
    x = d[d.split == "test"].copy()
    meta = config(M / "D5_model_metadata.json")
    o = pd.read_csv(R / "D5_classification_oof_predictions.csv")
    src = pd.read_csv(SOURCE).sort_values("row_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        src,
        d.sort_values("row_id")[src.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=1e-13,
    )
    z = (d.actual_price - d.predicted_price) / d.predicted_price
    labels = np.select([z < -0.15, z > 0.15], [C[0], C[2]], default=C[1])
    checks = {
        "source sha256": (
            digest(SOURCE),
            digest(SOURCE)
            == "7955ed94543db99a6c02e85d774af653a286b998a125b492ac53b81af52fc644",
        ),
        "dataset sha256": (
            digest(DATA),
            all(v["dataset_hash"] == digest(DATA) for v in meta["models"].values()),
        ),
        "train / test / total": (
            f"{len(t)} / {len(x)} / {len(d)}",
            len(t) + len(x) == len(d) and len(x) > 0,
        ),
        "test groups": (x.group_id.nunique(), x.group_id.notna().all()),
        "duplicate row IDs": (d.row_id.duplicated().sum(), d.row_id.is_unique),
        "test missing cells": (x.isna().sum().sum(), not x.isna().any().any()),
        "row overlap": (
            len(set(t.row_id) & set(x.row_id)),
            not set(t.row_id) & set(x.row_id),
        ),
        "group overlap": (
            len(set(t.group_id) & set(x.group_id)),
            not set(t.group_id) & set(x.group_id),
        ),
        "test labels": (", ".join(C), set(x[KEY]) == set(C)),
        "D2 mismatches": (
            sum(labels != d[KEY]),
            np.allclose(z, d.price_deviation) and all(labels == d[KEY]),
        ),
        "Member C fields matched by ID": (len(src), True),
        "D5 OOF rows train only": (
            len(o),
            o.row_id.tolist() == t.row_id.tolist()
            and o.group_id.tolist() == t.group_id.tolist()
            and o.actual_deal_label.tolist() == t[KEY].tolist(),
        ),
        "CV winner": (
            meta["best"],
            meta["best"] == BEST == read("model_comparison").cv_f1_macro.idxmax()
            and meta["dataset_status"] == STATUS,
        ),
    }
    save(
        "test_set_validation",
        [dict(check=k, value=v, passed=b) for k, (v, b) in checks.items()],
    )
    check(all(b for v, b in checks.values()), "D6 validation failed")
    save(
        "test_class_distribution",
        [
            dict(label=c, support=sum(x[KEY] == c), share=(x[KEY] == c).mean())
            for c in C
        ],
    )
    return t, x, meta


def load_models(t, x, meta):
    sets = config(R / "D4_feature_sets.json")["feature_sets"]
    selected = config(R / "D5_selected_feature_sets.json")["selected"]
    params = config(R / "D5_best_hyperparameters.json")
    loaded = {}
    rows = []
    for f, m in meta["models"].items():
        k = m["model_name"]
        key = "best" if f == "D5_best_classifier.joblib" else k
        p = joblib.load(M / f)
        cols = m["input_features"]
        num, cat = m["numerical_features"], m["categorical_features"]
        check(
            isinstance(p, Pipeline)
            and cols == sets[selected[k]] == list(p.feature_names_in_) == num + cat,
            f,
        )
        check(
            set(cols)
            <= set(
                "year car_age engine_size mileage mileage_per_year actual_price brand model gear_type state brand_group region body_type".split()
            ),
            f,
        )
        check(
            m["training_sample_count"] == len(t)
            and m["dataset_status"] == STATUS
            and m["target_column"] == KEY
            and m["label_threshold"] == 0.15
            and m["class_names"] == C
            and set(p.classes_) == set(C),
            f,
        )
        check(
            all(pd.api.types.is_numeric_dtype(x[a]) for a in num)
            and all(x[a].map(type).eq(str).all() for a in cat),
            f,
        )
        prep = p[0]
        for obj in [p, prep, p[-1]]:
            check_is_fitted(obj)
        check(
            [list(q[2]) for q in prep.transformers_[:2]] == [num, cat]
            and prep.named_transformers_["cat"].named_steps["encode"].handle_unknown
            == "ignore",
            f,
        )
        check(
            params[k] == m["best_hyperparameters"]
            and all(p[-1].get_params()[a] == b for a, b in params[k].items()),
            f,
        )
        check((M / f).stat().st_size == m["model_file_size"], f)
        loaded[key] = (p, cols, M / f)
        rows.append(
            dict(
                file=f,
                model=k,
                feature_set=selected[k],
                features=" | ".join(cols),
                numeric=" | ".join(num),
                categorical=" | ".join(cat),
                parameters=json.dumps(params[k]),
                sha256=digest(M / f),
                verified=True,
            )
        )
    check(
        set(loaded) == set(MODELS + ["best"])
        and digest(loaded["best"][2]) == digest(loaded[BEST][2]),
        "Model inventory or alias mismatch",
    )
    save("model_loading_validation", rows)
    return loaded


def evaluate(t, x, meta):
    loaded = load_models(t, x, meta)
    original = x.copy(deep=True)
    out = (
        x.copy()
        .rename(columns={KEY: "actual_deal_label"})
        .drop(columns=["deal_label_10", "deal_label_20"])
    )
    y = x[KEY]
    metrics = []
    details = []
    times = []
    summaries = []
    matrices = [[], []]
    cv = read("model_comparison")
    oof = read("oof_model_comparison")
    gap = read("generalization_analysis")
    gen = []
    for k in MODELS:
        p, cols, path = loaded[k]
        X = x[cols].copy()
        start = time.perf_counter()
        pred = p.predict(X)
        ms = (time.perf_counter() - start) * 1000
        check(
            len(pred) == len(y) and set(pred) <= set(C) and X.index.equals(y.index), k
        )
        pd.testing.assert_frame_equal(X, x[cols])
        out[k.lower() + "_prediction"] = pred
        times.append(
            dict(
                model=k, batch_ms=ms, ms_per_row=ms / len(x), bytes=path.stat().st_size
            )
        )
        rep = classification_report(
            y, pred, labels=C, output_dict=True, zero_division=0
        )
        a = rep["macro avg"]
        metrics.append(
            dict(
                model=k,
                selected=k == BEST,
                accuracy=rep["accuracy"],
                macro_precision=a["precision"],
                macro_recall=a["recall"],
                macro_f1=a["f1-score"],
                weighted_f1=rep["weighted avg"]["f1-score"],
                balanced_accuracy=balanced_accuracy_score(y, pred),
                correct=sum(pred == y),
                errors=sum(pred != y),
            )
        )
        for c in C + ["macro avg", "weighted avg"]:
            details.append(
                dict(
                    model=k,
                    label=c,
                    **rep[c],
                    predicted=sum(pred == c) if c in C else len(y),
                )
            )
        summaries.append(
            dict(model=k, **{c: rep[c]["f1-score"] for c in C}, macro_f1=a["f1-score"])
        )
        for rows, normal in zip(matrices, [None, "true"]):
            cm = confusion_matrix(y, pred, labels=C, normalize=normal)
            rows.extend(
                dict(model=k, reference=c, **dict(zip(C, row))) for c, row in zip(C, cm)
            )
        tr, v = cv.loc[k, ["train_f1_macro", "cv_f1_macro"]]
        if k != "Dummy":
            check(
                np.allclose(
                    [tr, v], gap.loc[k, ["train_f1_macro", "cv_f1_macro"]].astype(float)
                ),
                k,
            )
        check(np.isclose(v, oof.loc[k, "mean_fold_macro_f1"]), k)
        gen.append(
            dict(
                model=k,
                mean_cv_train=tr,
                mean_cv=v,
                pooled_oof=oof.loc[k, "pooled_macro_f1"],
                test=a["f1-score"],
                train_cv_gap=tr - v,
                cv_test_gap=v - a["f1-score"],
            )
        )
    pd.testing.assert_frame_equal(original, x)
    out["best_model_prediction"] = out[BEST.lower() + "_prediction"]
    save("test_predictions", out)
    save("prediction_efficiency", times)
    save("test_model_comparison", metrics)
    save("per_class_metrics", summaries)
    report = save("classification_reports", details)
    save("best_model_classification_report", report[report.model == BEST])
    for prefix, rows in zip(["", "normalized_"], matrices):
        save(prefix + "confusion_matrices", rows)
    save("generalisation_comparison", gen)
    return out
