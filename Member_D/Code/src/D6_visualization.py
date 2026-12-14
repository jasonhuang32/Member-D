import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from src.D6_model_evaluation import R, ROOT, C, MODELS, BEST

colors = ["#176A71", "#37578C", "#BB572A", "#86669F"]
F = ROOT / "figures"


def data(name):
    return pd.read_csv(R / f"D6_{name}.csv").drop(columns="dataset_status")


def chart(title, size=(9, 5)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(
        title, loc="left", pad=29, fontsize=15, fontweight="bold", color="#142E47"
    )
    ax.text(
        0,
        1.025,
        "PROVISIONAL    /    AIT201     •     D6     /     D5 CV selection: GB     /     Test n = 194",
        transform=ax.transAxes,
        fontsize=9,
        color="#486477",
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, name):
    fig.savefig(F / f"D6_{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def bars(name, title, df, labels, ylabel, percent=False):
    fig, ax = chart(title, (10, 5.4))
    x = np.arange(len(df))
    w = 0.78 / len(labels)
    for i, (col, label) in enumerate(labels.items()):
        b = ax.bar(
            x + (i - (len(labels) - 1) / 2) * w,
            df[col],
            w * 0.94,
            label=label,
            color=colors[i],
        )
        ax.bar_label(b, fmt="%.1f%%" if percent else "%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, df.index)
    ax.set_ylim(0, 100 if percent else 1.07)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    if len(labels) > 1:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=4, frameon=False
        )
    finish(fig, name)


def draw():
    perf = data("test_model_comparison").set_index("model")
    bars(
        "test_model_comparison",
        "Independent test performance",
        perf,
        {"accuracy": "Accuracy", "macro_f1": "Macro F1"},
        "Score",
    )
    for metric, slug in [("f1-score", "f1"), ("recall", "recall")]:
        df = (
            data("classification_reports")
            .pivot(index="model", columns="label", values=metric)
            .loc[MODELS, C]
        )
        bars(
            "per_class_" + slug + "_comparison",
            "Test " + ("F1" if slug == "f1" else "recall") + " by reference class",
            df,
            dict(zip(C, C)),
            "Score",
        )
    for norm in [False, True]:
        cm = data(("normalized_" if norm else "") + "confusion_matrices")
        for k in MODELS:
            a = cm[cm.model == k][C].to_numpy()
            fig, ax = chart(
                k
                + (
                    "  |  Share within each reference class"
                    if norm
                    else "  |  Listings by reference and prediction"
                ),
                (6.6, 5.4),
            )
            ax.imshow(a, cmap="Blues", vmin=0, vmax=1 if norm else 114, aspect="auto")
            ax.set(
                xticks=range(3),
                yticks=range(3),
                xticklabels=C,
                yticklabels=C,
                xlabel="Predicted class",
                ylabel="Reference class",
            )
            for (i, j), v in np.ndenumerate(a):
                ax.text(
                    j,
                    i,
                    f"{v:.1%}" if norm else str(v),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color="white" if v > (0.53 if norm else 60) else "#132F48",
                )
            if k == BEST and not norm:
                for txt in ax.texts[-9:]:
                    j, i = txt.get_position()
                    txt.set_text(f"{a[i,j]}  ({a[i,j]/a[i].sum():.1%})")
                    txt.set_fontsize(12)
                fig.savefig(
                    F / "D6_GB_confusion_matrix.png", dpi=300, bbox_inches="tight"
                )
                for txt in ax.texts[-9:]:
                    j, i = txt.get_position()
                    txt.set_text(str(a[i, j]))
                    txt.set_fontsize(16)
            finish(
                fig,
                ("best_model" if k == BEST else k)
                + ("_normalized" if norm else "")
                + "_confusion_matrix",
            )
    bars(
        "train_cv_test_comparison",
        "Macro F1 across evaluation stages",
        data("generalisation_comparison").set_index("model"),
        dict(
            mean_cv_train="Mean training fold",
            mean_cv="Mean validation fold",
            test="Independent test",
        ),
        "Macro F1",
    )
    err = data("error_type_summary")
    fig, ax = chart("GB  |  Direction of the 69 errors")
    b = ax.barh(
        err.reference + " → " + err.predicted,
        err.errors,
        color=[
            colors[2] if abs(C.index(a) - C.index(b)) == 2 else colors[0]
            for a, b in zip(err.reference, err.predicted)
        ],
    )
    ax.invert_yaxis()
    ax.bar_label(b, padding=4)
    ax.set_xlabel("Listings   •   Orange indicates an opposite-class error")
    ax.set_xlim(0, 25)
    finish(fig, "error_type_distribution")
    df = data("error_severity_analysis")
    fig, ax = chart("How far did predictions miss?")
    left = np.zeros(len(df))
    for i, col in enumerate(["correct", "adjacent", "opposite"]):
        v = df[col + "_rate"]
        ax.barh(df.model, v, left=left, color=colors[i], label=col.title())
        for j, n in enumerate(df[col]):
            if n:
                ax.text(
                    left[j] + v[j] / 2,
                    j,
                    str(n),
                    fontsize=9,
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                )
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of test listings   •   Labels show counts")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    finish(fig, "error_severity_comparison")
    for name, title, df, labels in [
        (
            "boundary_error_distribution",
            "GB  |  Distance to the nearest ±15% boundary",
            data("boundary_error_analysis"),
            ["0–2 pp", ">2–5 pp", ">5–10 pp", ">10 pp"],
        ),
        (
            "vehicle_subgroup_analysis",
            "GB  |  Errors by asking price and model familiarity",
            pd.concat(
                [
                    data("price_range_analysis"),
                    data("unseen_category_analysis").query("feature=='model'"),
                ]
            ),
            ["Low price", "Mid price", "High price", "Seen model", "Unseen model"],
        ),
    ]:
        df = df.copy()
        df.index = [
            f"{s}\n{e}/{n} errors" for s, e, n in zip(labels, df.errors, df.samples)
        ]
        df["rate"] = 100 * df.error_rate
        bars(name, title, df, {"rate": "Error rate"}, "Error rate (%)", True)
    x = data("test_predictions")
    fig, ax = chart("GB  |  Errors across signed price deviations", (10, 5))
    d = (x.actual_deal_label.map(C.index) - x.best_model_prediction.map(C.index)).abs()
    for i, label in enumerate(["Correct", "Adjacent", "Opposite"]):
        b = x[d == i]
        ax.scatter(
            b.price_deviation * 100,
            b.actual_price,
            s=30 + i * 16,
            marker=["o", "^", "X"][i],
            color=colors[i],
            alpha=0.8,
            label=label,
        )
    ax.axvspan(-15, 15, color="#607691", alpha=0.1)
    for v in [-15, 15]:
        ax.axvline(v, color="grey", ls="--")
    ax.set(
        xlabel="Asking price deviation from regression estimate (%)",
        ylabel="Asking price (RM, log scale)",
        yscale="log",
    )
    ax.legend(frameon=False)
    finish(fig, "price_deviation_error_plot")
    ci = data("bootstrap_confidence_intervals")
    fig, ax = chart("GB  |  Group bootstrap 95% intervals", (8, 3.5))
    ax.errorbar(
        ci.point,
        [1, 0],
        xerr=[ci.point - ci.lower, ci.upper - ci.point],
        fmt="o",
        color=colors[0],
        capsize=6,
    )
    for i, r in ci.iterrows():
        ax.text(
            r.upper + 0.02,
            1 - i,
            f"{r.point:.3f} [{r.lower:.3f}, {r.upper:.3f}]",
            va="center",
        )
    ax.set(
        xlim=(0, 1),
        ylim=(-0.6, 1.6),
        yticks=[1, 0],
        yticklabels=ci.metric,
        xlabel="Test score   •   2,000 resamples of 187 groups",
    )
    finish(fig, "confidence_intervals")

