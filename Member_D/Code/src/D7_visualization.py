"""English print figures for the provisional D7 experiment."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.D7_threshold_training import ROOT, C, COLORS, T, read, np


def finish(fig, name, title, foot):
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#193550", y=0.96)
    fig.text(
        0.5,
        0.035,
        "AIT201   /   D7   •   Provisional     |     " + foot,
        ha="center",
        fontsize=9,
        color="#43596b",
    )
    fig.tight_layout(rect=(0.015, 0.145 if len(fig.axes) > 1 else 0.08, 0.985, 0.90))
    fig.savefig(ROOT / "figures" / f"D7_{name}.png", dpi=300)
    plt.close(fig)


def chart(
    name,
    title,
    series,
    labels,
    unit="Score",
    line=False,
    err=None,
    scope="Test • 194 listings",
):
    fig, ax = plt.subplots(figsize=(8, 4.9))
    x = np.arange(3)
    for i, (v, label) in enumerate(zip(series, labels)):
        if line:
            ax.plot(x, v, "o-", lw=2.4, ms=7, label=label, color=COLORS[i])
        else:
            w = 0.78 / len(labels)
            bars = ax.bar(
                x + (i - (len(labels) - 1) / 2) * w,
                v,
                w * 0.92,
                color=COLORS[i],
                label=label,
                yerr=err if i == 1 else None,
                capsize=4,
            )
            ax.bar_label(
                bars,
                fmt=(
                    "%.0f"
                    if unit == "Listings"
                    else "%.3f" if unit == "Score" else "%.2f"
                ),
                padding=4,
                fontsize=9,
            )
    ax.set_xticks(x, ["±10%", "±15%", "±20%"])
    ax.set(
        xlabel="Pricing tolerance",
        ylabel=unit,
        ylim=(0, 1 if unit == "Score" else np.max(series) * 1.17),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    finish(
        fig,
        name,
        title,
        scope + (" • Only marked thresholds evaluated" if line else ""),
    )


def heat(data, names, name, title, percent=False, transition=False):
    fig, axes = plt.subplots(
        1, len(names), figsize=(4.4 * len(names) + 0.8, 4.8), squeeze=False
    )
    for ax, m, label in zip(axes[0], data, names):
        hi = 1 if percent else np.max(data)
        ax.imshow(m, vmin=0, vmax=hi, cmap="Blues")
        ax.set_xticks(range(3), C, fontsize=9)
        ax.set_yticks(range(3), C, fontsize=9)
        ax.set(
            title=label,
            xlabel="Wider tolerance" if transition else "Predicted class",
            ylabel="Narrower tolerance" if transition else "Reference class",
        )
        for (i, j), v in np.ndenumerate(m):
            ax.text(
                j,
                i,
                f"{v:.1%}" if percent else str(int(v)),
                ha="center",
                va="center",
                color="white" if v > hi * 0.55 else "#122d47",
                fontsize=12,
            )
    finish(
        fig,
        name,
        title,
        (
            "All 968 listings • Counts"
            if transition
            else "Test • 194 listings • " + ("Row percentages" if percent else "Counts")
        ),
    )


def draw(d):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#29445a",
        }
    )
    q = read("D7_threshold_summary")
    chart(
        "class_distribution_comparison",
        "Reference classes by tolerance",
        [q[k] for k in C],
        C,
        "Listings",
        scope="All 968 listings",
    )
    r = read("D7_class_imbalance_analysis")
    chart(
        "class_imbalance_comparison",
        "Class imbalance across partitions",
        [r[r.split == s].ratio.values for s in ["all", "train", "test"]],
        ["Overall", "Training", "Test"],
        "Largest / smallest class",
        scope="Higher ratios indicate greater imbalance",
    )
    cv = read("D7_cv_results").query("model=='GB'")
    chart(
        "cv_performance_comparison",
        "Grouped cross-validation",
        [cv.accuracy, cv.macro_f1],
        ["Accuracy", "Macro F1"],
        err=cv.macro_f1_std,
        scope="Training • Five folds • Bars on Macro F1 show ±1 SD",
    )
    chart(
        "test_performance_comparison",
        "Independent test performance",
        [q.test_accuracy, q.test_macro_f1, q.test_weighted_f1],
        ["Accuracy", "Macro F1", "Weighted F1"],
    )
    for k, field in [("f1", "F1"), ("recall", "recall")]:
        chart(
            f"per_class_{k}_comparison",
            "Test " + field + " by class",
            [q[c + "_" + ("f1-score" if k == "f1" else k)] for c in C],
            C,
            line=True,
        )
    chart(
        "baseline_comparison",
        "Test Macro F1 against the majority baseline",
        [q.test_macro_f1, q.dummy_test_macro_f1],
        ["Gradient Boosting", "Dummy"],
    )
    for pre in ["", "normalized_"]:
        mats = read("D7_" + pre + "confusion_matrices")[C].values.reshape(3, 3, 3)
        labels = [f"±{t}%" for t in T]
        heat(
            mats,
            labels,
            pre + "confusion_matrix_comparison",
            "Test confusion matrices",
            bool(pre),
        )
        if not pre:
            for t, label, m in zip(T, labels, mats):
                heat(
                    [m],
                    [label],
                    f"threshold_{t}_confusion_matrix",
                    "Test confusion matrix",
                )
    heat(
        read("D7_label_transition_matrices")
        .query("split=='all'")[C]
        .values.reshape(3, 3, 3),
        ["10% → 15%", "15% → 20%", "10% → 20%"],
        "label_transition_heatmaps",
        "Reference label transitions",
        transition=True,
    )
    fig, ax = plt.subplots(figsize=(9, 4.9))
    ax.hist(
        d.price_deviation * 100,
        bins=np.arange(-90, 141, 2.5),
        color="#aac1d4",
        edgecolor="white",
        lw=0.5,
    )
    for t, c in zip(T, COLORS):
        for sign in [-1, 1]:
            ax.axvline(
                sign * t,
                color=c,
                ls="--",
                lw=1.7,
                label=f"±{t}%" if sign == 1 else None,
            )
    ax.legend(frameon=False, title="Fair limits")
    ax.set(xlabel="Relative price deviation (%)", ylabel="Listings")
    finish(
        fig,
        "price_deviation_thresholds",
        "Listing prices relative to predicted prices",
        "All 968 listings • The interval between matching lines includes both endpoints",
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    z = read("D7_threshold_stability_summary").iloc[[0, 2, 3]]
    for i, k in enumerate(["stable", "sensitive"]):
        left = i * z.stable_pct
        ax.barh(
            range(3),
            z[k + "_pct"],
            left=left,
            color=["#315880", "#a84921"][i],
            label=k.title(),
            height=0.62,
        )
        for j, (n, p, l) in enumerate(zip(z[k], z[k + "_pct"], left)):
            ax.text(
                l + p / 2, j, f"{n} ({p:.1f}%)", color="white", va="center", ha="center"
            )
    ax.set_yticks(range(3), ["All references", "Test references", "Test predictions"])
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    ax.set(xlim=(0, 100), xlabel="Share of listings (%)")
    finish(
        fig,
        "vehicle_threshold_stability",
        "Stability across all three thresholds",
        "Stable means the same class at all three tolerances",
    )

