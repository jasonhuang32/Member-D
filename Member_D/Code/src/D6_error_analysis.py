import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.D6_model_evaluation import C, MODELS, BEST, save, R


def grouped(x, groups, cutoffs=""):
    rows = []
    for g, b in x.groupby(groups, observed=False, sort=True):
        n = len(b)
        errors = int((b.distance > 0).sum())
        valid = n >= 10 and set(b.actual_deal_label) == set(C)
        rows.append(
            dict(
                group=str(g),
                samples=n,
                correct=n - errors,
                errors=errors,
                accuracy=1 - errors / n if n else np.nan,
                error_rate=errors / n if n else np.nan,
                opposite=int((b.distance == 2).sum()),
                macro_f1=(
                    f1_score(
                        b.actual_deal_label,
                        b.best_model_prediction,
                        labels=C,
                        average="macro",
                        zero_division=0,
                    )
                    if valid
                    else np.nan
                ),
                support="Insufficient Support" if n < 10 else "OK",
                cutoffs=cutoffs or "N/A",
                **{c: int(sum(b.actual_deal_label == c)) for c in C},
            )
        )
    return pd.DataFrame(rows)


def bootstrap(x):
    rng = np.random.default_rng(42)
    groups = pd.factorize(x.group_id)[0]
    n = groups.max() + 1
    cells = (
        3 * x.actual_deal_label.map(C.index).to_numpy()
        + x.best_model_prediction.map(C.index).to_numpy()
    )
    counts = np.zeros((n, 9), int)
    np.add.at(counts, (groups, cells), 1)
    draws = counts[rng.integers(n, size=(2000, n))].sum(axis=1).reshape(-1, 3, 3)
    diag = np.diagonal(draws, axis1=1, axis2=2)
    den = draws.sum(1) + draws.sum(2)
    scores = [
        diag.sum(1) / draws.sum((1, 2)),
        np.divide(2.0 * diag, den, out=np.zeros_like(den, float), where=den > 0).mean(
            1
        ),
    ]
    save(
        "bootstrap_confidence_intervals",
        [
            dict(
                metric=name,
                point=v,
                lower=np.quantile(s, 0.025),
                upper=np.quantile(s, 0.975),
                groups=n,
                draws=len(s),
                seed=42,
                missing_class_draws=int((draws.sum(2) == 0).any(axis=1).sum()),
            )
            for name, v, s in zip(
                ["Accuracy", "Macro F1"],
                [
                    (x.distance == 0).mean(),
                    f1_score(
                        x.actual_deal_label, x.best_model_prediction, average="macro"
                    ),
                ],
                scores,
            )
        ],
    )


def analyse(t, x):
    x = x.copy()
    y = x.actual_deal_label
    p = x.best_model_prediction
    severity = []
    base = {}
    for k in MODELS:
        pred = x[k.lower() + "_prediction"]
        d = (y.map(C.index) - pred.map(C.index)).abs()
        if k == BEST:
            x["distance"] = d
        counts = [int(sum(d == i)) for i in range(3)]
        severity.append(
            dict(
                model=k,
                correct=counts[0],
                adjacent=counts[1],
                opposite=counts[2],
                correct_rate=counts[0] / len(x),
                adjacent_rate=counts[1] / len(x),
                opposite_rate=counts[2] / len(x),
            )
        )
        base[k] = np.array(
            [
                (d == 0).mean(),
                f1_score(y, pred, average="macro"),
                (pred[y == C[0]] == C[0]).mean(),
                (pred[y == C[2]] == C[2]).mean(),
                (d == 2).mean(),
            ]
        )
    save("error_severity_analysis", severity)
    save(
        "baseline_comparison",
        [
            dict(
                metric=m,
                dummy=a,
                selected=b,
                absolute_change=b - a,
                relative_change_pct=100 * (b - a) / a if a else np.nan,
            )
            for m, a, b in zip(
                [
                    "Accuracy",
                    "Macro F1",
                    "Underpriced recall",
                    "Overpriced recall",
                    "Opposite error rate",
                ],
                base["Dummy"],
                base[BEST],
            )
        ],
    )
    bad = y != p
    x["boundary_pp"] = (x.price_deviation.abs() - 0.15).abs() * 100
    save(
        "best_model_misclassified_samples",
        x[bad]
        .drop(columns=[k.lower() + "_prediction" for k in MODELS])
        .rename(columns={"best_model_prediction": "predicted_deal_label"}),
    )
    rows = []
    for a in C:
        for b in C:
            if a == b:
                continue
            n = sum((y == a) & (p == b))
            rows.append(
                dict(
                    reference=a,
                    predicted=b,
                    errors=n,
                    pct_all_errors=100 * n / bad.sum(),
                    pct_reference=100 * n / sum(y == a),
                )
            )
    save("error_type_summary", rows)
    bins = pd.cut(
        x.boundary_pp.round(10),
        [-1, 2, 5, 10, np.inf],
        labels=["Very near", "Near", "Moderate", "Far"],
    )
    save("boundary_error_analysis", grouped(x, bins, "0-2 | (2,5] | (5,10] | >10 pp"))
    save("brand_group_analysis", grouped(x, x.brand_group))
    for col, file in [
        ("car_age", "car_age"),
        ("mileage", "mileage"),
        ("actual_price", "price_range"),
    ]:
        a, b = t[col].quantile([1 / 3, 2 / 3])
        groups = pd.cut(
            x[col], [-np.inf, a, b, np.inf], labels=["Low", "Middle", "High"]
        )
        save(
            file + "_analysis",
            grouped(x, groups, f"<= {a:g} | > {a:g} to {b:g} | > {b:g}"),
        )
    unseen = []
    for col in ["brand", "model", "gear_type", "body_type", "state", "region"]:
        mask = ~x[col].isin(t[col])
        labels = pd.Categorical(
            np.where(mask, "Unseen", "Seen"), categories=["Seen", "Unseen"]
        )
        frame = grouped(x, labels)
        frame["feature"] = col
        frame["distinct_values"] = [
            x.loc[~mask, col].nunique(),
            x.loc[mask, col].nunique(),
        ]
        unseen.append(frame)
    save("unseen_category_analysis", pd.concat(unseen))
    bootstrap(x)
