"""Separate deterministic label changes from model changes."""

from src.D7_threshold_training import C, T, save, read, check, confusion_matrix, pd, np

pairs = [(10, 15), (15, 20), (10, 20)]


def analyse(d, out, a, b):
    dist, changes, mats, valid, cm, norm, err, stable = [], [], [], [], [], [], [], []
    for split, s in [
        ("all", d),
        ("train", d[d.split == "train"]),
        ("test", d[d.split == "test"]),
    ]:
        for t in T:
            n = s[f"deal_label_{t}"].value_counts().reindex(C, fill_value=0)
            dist.append(
                dict(
                    threshold=t,
                    split=split,
                    total=len(s),
                    **n.to_dict(),
                    **(100 * n / len(s)).add_suffix("_pct").to_dict(),
                    ratio=n.max() / n.min() if n.min() else np.inf,
                )
            )
        for i, j in pairs:
            m = confusion_matrix(s[f"deal_label_{i}"], s[f"deal_label_{j}"], labels=C)
            delta = int(m.sum() - m.trace())
            key = dict(split=split, transition=f"{i} to {j}")
            changes.append(
                dict(
                    **key, changed=delta, unchanged=len(s) - delta, rate=delta / len(s)
                )
            )
            bad = m[1, 0] + m[1, 2] + m[0, 2] + m[2, 0]
            check(bad == 0, "nonmonotone labels")
            valid.append(dict(**key, violations=bad, fair_gain=delta))
            for label, row in zip(C, m):
                mats.append(dict(**key, origin=label, **dict(zip(C, row))))
    z = pd.DataFrame(dist)
    overall = save("class_distribution", z[z.split == "all"])
    save("split_class_distribution", z[z.split != "all"])
    save(
        "class_imbalance_analysis",
        z[["threshold", "split", "ratio"]].assign(
            smallest=z[C].min(axis=1), largest=z[C].max(axis=1)
        ),
    )
    save("label_transition_matrices", mats)
    save("label_transition_summary", changes)
    save("label_monotonicity_validation", valid)
    ref = d[["split", "price_deviation"] + [f"deal_label_{i}" for i in T]].copy()
    ref["band"] = pd.cut(
        ref.price_deviation.abs(),
        [-1, 0.1, 0.15, 0.2, np.inf],
        labels=["<=10%", "(10%,15%]", "(15%,20%]", ">20%"],
    )
    ref["stable"] = ref.iloc[:, 2:5].nunique(axis=1) == 1
    for i, j in pairs[:2]:
        check(
            (
                (ref[f"deal_label_{i}"] != ref[f"deal_label_{j}"])
                == (ref.band == f"({i}%,{j}%]")
            ).all(),
            "band",
        )
    save("vehicle_threshold_stability", ref.reset_index())
    pred = out[[f"prediction_threshold_{t}" for t in T]].copy()
    pred["stable"] = pred.nunique(axis=1) == 1
    pred["reference_stable"] = ref.loc[out.index, "stable"]
    for i, j in pairs:
        x, y = pred[f"prediction_threshold_{i}"], pred[f"prediction_threshold_{j}"]
        pred[f"violation_{i}_{j}"] = (x != y) & (y != "Fair")
    pred["nonmonotone"] = pred.filter(like="violation").any(axis=1)
    save("prediction_stability", pred.reset_index())
    for label, s in [
        ("all", ref),
        ("train", ref[ref.split == "train"]),
        ("test", ref[ref.split == "test"]),
        ("test_predictions", pred),
    ]:
        stable.append(
            dict(
                scope=label,
                stable=s.stable.sum(),
                sensitive=(~s.stable).sum(),
                stable_pct=s.stable.mean() * 100,
                sensitive_pct=(~s.stable).mean() * 100,
                nonmonotone=(
                    pred.nonmonotone.sum() if label == "test_predictions" else 0
                ),
            )
        )
    save("threshold_stability_summary", stable)
    for t in T:
        m = confusion_matrix(
            out[f"deal_label_{t}"], out[f"prediction_threshold_{t}"], labels=C
        )
        for label, row in zip(C, m):
            cm.append(dict(threshold=t, reference=label, **dict(zip(C, row))))
            norm.append(
                dict(threshold=t, reference=label, **dict(zip(C, row / row.sum())))
            )
        opp = m[0, 2] + m[2, 0]
        adj = m.sum() - m.trace() - opp
        err.append(
            dict(
                threshold=t,
                correct=m.trace(),
                adjacent=adj,
                opposite=opp,
                adjacent_rate=adj / m.sum(),
                opposite_rate=opp / m.sum(),
                predicted_fair=m[:, 1].sum(),
                reference_fair=m[1].sum(),
            )
        )
    save("confusion_matrices", cm)
    save("normalized_confusion_matrices", norm)
    save("error_severity_comparison", err)
    summary = (
        overall.set_index("threshold")
        .join(a)
        .join(
            b[
                ["cv_accuracy", "cv_macro_f1", "test_accuracy", "test_macro_f1"]
            ].add_prefix("dummy_")
        )
    )
    for metric in ["cv_macro_f1", "test_macro_f1"]:
        summary[metric + "_gain"] = a[metric] - b[metric]
    pc = read("D7_per_class_metrics")
    for k in ["precision", "recall", "f1-score", "support"]:
        summary = summary.join(
            pc.pivot(index="threshold", columns="label", values=k)[C].add_suffix(
                "_" + k
            )
        )
    save("threshold_summary", summary.reset_index())
