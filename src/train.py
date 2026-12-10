"""
Full NSL-KDD study: trains four models and writes every result table, figure
and the deployed model.

Run from the repository root:
    python src/train.py
Takes about 10-15 minutes on a laptop CPU or in Google Colab.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nids import CATEGORY_ORDER, FEATURES, load_all, make_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
MODELS = ROOT / "models"
for d in (RES, FIG, MODELS):
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2]
DEPLOYED = "Gradient Boosting"  # small file and fast predictions, chosen for the web app

# colours for the figures: black, white and blue
INK, RUST, AMBER, OLIVE, PLUM, SAND = "#111111", "#1d4ed8", "#60a5fa", "#0b2a66", "#3b82f6", "#c9ced6"
MODEL_COLOURS = {"Logistic Regression": SAND, "Random Forest": AMBER,
                 "Gradient Boosting": RUST, "Neural Network (MLP)": OLIVE}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.titleweight": "bold", "figure.dpi": 110})


def make_models(seed):
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, random_state=seed),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                              max_iter=200, random_state=seed),
    }


def pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def binary_metrics(y, p, score):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
            "recall (detection rate)": recall_score(y, p), "f1": f1_score(y, p),
            "false alarm rate": fp / (fp + tn), "roc_auc": roc_auc_score(y, score)}


def bootstrap_ci(y, p, n=1000, seed=0):
    """95% CI for accuracy and F1 by resampling test records."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    yb, pb = y[idx], p[idx]
    acc = (yb == pb).mean(1)
    tp = ((yb == 1) & (pb == 1)).sum(1)
    fp = ((yb == 0) & (pb == 1)).sum(1)
    fn = ((yb == 1) & (pb == 0)).sum(1)
    f1 = 2 * tp / (2 * tp + fp + fn)
    q = lambda a: np.percentile(a, [2.5, 97.5])
    return q(acc), q(f1)


def main():
    t0 = time.time()
    train, test, test21 = load_all(ROOT / "data")
    X_tr, y_tr = train[FEATURES], train["is_attack"].values
    sets = {"KDDTest+": test, "KDDTest-21": test21}
    print(f"train {len(train):,}  test+ {len(test):,}  test-21 {len(test21):,}")

    seen_attacks = set(train["attack"]) - {"normal"}
    test["seen"] = test["attack"].isin(seen_attacks) | (test["attack"] == "normal")
    unseen_names = sorted(set(test["attack"]) - seen_attacks - {"normal"})

    # dataset summary
    summary = []
    for name, df in [("KDDTrain+", train), ("KDDTest+", test), ("KDDTest-21", test21)]:
        row = {"set": name, "records": len(df), "attack share": df["is_attack"].mean()}
        row.update({c: int((df["category"] == c).sum()) for c in CATEGORY_ORDER})
        row["attack types"] = df.loc[df.is_attack == 1, "attack"].nunique()
        summary.append(row)
    pd.DataFrame(summary).to_csv(RES / "dataset_summary.csv", index=False)

    # ---------- Experiment 1: random split of the training file ----------
    rows = []
    Xa, Xb, ya, yb = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=0)
    for name, m in make_models(0).items():
        pl = pipe(m).fit(Xa, ya)
        s = pl.predict_proba(Xb)[:, 1]
        r = binary_metrics(yb, (s >= 0.5).astype(int), s)
        rows.append({"model": name, "evaluation": "Random 80/20 split of KDDTrain+", "seed": 0, **r})
        print(f"[random split] {name}: acc {r['accuracy']:.4f}")

    # ---------- Experiment 2: official test sets, 3 seeds ----------
    fitted, scores = {}, {}
    for seed in SEEDS:
        for name, m in make_models(seed).items():
            if name == "Logistic Regression" and seed > 0:   # deterministic, no need to refit
                pl = fitted[(name, 0)]
            else:
                t = time.time()
                pl = pipe(m).fit(X_tr, y_tr)
                print(f"fit {name} seed {seed} in {time.time() - t:.0f}s")
            fitted[(name, seed)] = pl
            for sname, df in sets.items():
                s = pl.predict_proba(df[FEATURES])[:, 1]
                scores[(name, seed, sname)] = s
                r = binary_metrics(df["is_attack"].values, (s >= 0.5).astype(int), s)
                rows.append({"model": name, "evaluation": sname, "seed": seed, **r})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RES / "metrics_per_seed.csv", index=False)

    metric_cols = ["accuracy", "precision", "recall (detection rate)", "f1", "false alarm rate", "roc_auc"]
    agg = per_seed.groupby(["evaluation", "model"], sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a} {b}" for a, b in agg.columns]
    agg.reset_index().to_csv(RES / "metrics_binary.csv", index=False)

    # bootstrap CIs (seed 0, KDDTest+)
    ci_rows = []
    yt = test["is_attack"].values
    for name in make_models(0):
        p = (scores[(name, 0, "KDDTest+")] >= 0.5).astype(int)
        (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(yt, p)
        ci_rows.append({"model": name, "accuracy": accuracy_score(yt, p), "accuracy 95% CI low": a_lo,
                        "accuracy 95% CI high": a_hi, "f1": f1_score(yt, p),
                        "f1 95% CI low": f_lo, "f1 95% CI high": f_hi})
    pd.DataFrame(ci_rows).to_csv(RES / "ci_kddtest_plus.csv", index=False)

    # ---------- Experiment 3: what gets missed (by family, seen vs unseen) ----------
    cat_rows, seen_rows, type_rows = [], [], []
    for name in make_models(0):
        rates = {c: [] for c in CATEGORY_ORDER}
        seen_r, unseen_r = [], []
        for seed in SEEDS:
            flag = scores[(name, seed, "KDDTest+")] >= 0.5
            for c in CATEGORY_ORDER:
                rates[c].append(flag[(test["category"] == c).values].mean())
            atk = (test["is_attack"] == 1).values
            seen_r.append(flag[atk & test["seen"].values].mean())
            unseen_r.append(flag[atk & ~test["seen"].values].mean())
        for c in CATEGORY_ORDER:
            cat_rows.append({"model": name, "category": c, "records": int((test["category"] == c).sum()),
                             "flagged as attack (mean)": np.mean(rates[c]), "sd": np.std(rates[c])})
        n_seen = int(((test.is_attack == 1) & test.seen).sum())
        n_unseen = int(((test.is_attack == 1) & ~test.seen).sum())
        seen_rows.append({"model": name, "seen-type attacks": n_seen, "detected (seen)": np.mean(seen_r),
                          "unseen-type attacks": n_unseen, "detected (unseen)": np.mean(unseen_r)})
    pd.DataFrame(cat_rows).to_csv(RES / "detection_by_category.csv", index=False)
    pd.DataFrame(seen_rows).to_csv(RES / "seen_vs_unseen.csv", index=False)

    flag = scores[(DEPLOYED, 0, "KDDTest+")] >= 0.5
    for atk, g in test[test.is_attack == 1].groupby("attack"):
        type_rows.append({"attack": atk, "category": g["category"].iloc[0],
                          "in training data": atk in seen_attacks, "records": len(g),
                          "detected": flag[g.index].mean()})
    pd.DataFrame(type_rows).sort_values(["in training data", "records"], ascending=[True, False]) \
        .to_csv(RES / "detection_by_attack_type.csv", index=False)

    # ---------- Experiment 4: detection at a fixed false-alarm budget ----------
    fpr_rows = []
    for name in make_models(0):
        fpr, tpr, _ = roc_curve(yt, scores[(name, 0, "KDDTest+")])
        for budget in (0.01, 0.05, 0.10):
            fpr_rows.append({"model": name, "false alarm budget": budget,
                             "detection rate": float(np.interp(budget, fpr, tpr))})
    pd.DataFrame(fpr_rows).to_csv(RES / "detection_at_false_alarm_rate.csv", index=False)

    # ---------- Experiment 5: five-class model (which family is it?) ----------
    mc_rows = []
    cms = {}
    for label, weight in [("unweighted", None), ("class-balanced", "balanced")]:
        m = HistGradientBoostingClassifier(max_iter=300, random_state=0, class_weight=weight)
        pl = pipe(m).fit(X_tr, train["category"])
        pred = pl.predict(test[FEATURES])
        cms[label] = confusion_matrix(test["category"], pred, labels=CATEGORY_ORDER)
        pr, rc, f1, sup = precision_recall_fscore_support(test["category"], pred, labels=CATEGORY_ORDER,
                                                          zero_division=0)
        for i, c in enumerate(CATEGORY_ORDER):
            mc_rows.append({"weighting": label, "class": c, "precision": pr[i], "recall": rc[i],
                            "f1": f1[i], "support": int(sup[i])})
        mc_rows.append({"weighting": label, "class": "macro average", "precision": pr.mean(),
                        "recall": rc.mean(), "f1": f1.mean(), "support": int(sup.sum())})
        print(f"[5-class {label}] macro F1 {f1.mean():.3f}")
    pd.DataFrame(mc_rows).to_csv(RES / "multiclass_report.csv", index=False)

    # ---------- Experiment 6: which features matter ----------
    dep = fitted[(DEPLOYED, 0)]
    sample = test.sample(5000, random_state=0)
    imp = permutation_importance(dep, sample[FEATURES], sample["is_attack"], scoring="f1",
                                 n_repeats=5, random_state=0, n_jobs=1)
    fi = pd.DataFrame({"feature": FEATURES, "importance (F1 drop)": imp.importances_mean,
                       "sd": imp.importances_std}).sort_values("importance (F1 drop)", ascending=False)
    fi.to_csv(RES / "feature_importance.csv", index=False)

    # ---------- save the deployed model ----------
    joblib.dump(dep, MODELS / "nids_model.joblib", compress=3)
    dep_row = per_seed[(per_seed.model == DEPLOYED) & (per_seed.seed == 0) & (per_seed.evaluation == "KDDTest+")].iloc[0]
    info = {"model": DEPLOYED, "trained_on": "KDDTrain+ (125,973 records)", "threshold": 0.5,
            "kddtest_plus": {k: round(float(dep_row[k]), 4) for k in metric_cols},
            "sklearn_version": sklearn.__version__, "features": FEATURES}
    (MODELS / "model_info.json").write_text(json.dumps(info, indent=2))

    # a small labelled sample for the web app demo
    test.sample(300, random_state=7)[FEATURES + ["attack", "category"]] \
        .to_csv(ROOT / "data" / "sample_traffic.csv", index=False)

    make_figures(per_seed, pd.DataFrame(cat_rows), pd.DataFrame(seen_rows), cms["class-balanced"],
                 scores, yt, fi)
    run = {"run_seconds": round(time.time() - t0), "seeds": SEEDS, "sklearn": sklearn.__version__,
           "unseen_attack_types_in_test": unseen_names}
    (RES / "run_info.json").write_text(json.dumps(run, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


def make_figures(per_seed, cat, seen, cm, scores, yt, fi):
    names = list(MODEL_COLOURS)

    # Fig 1: random split vs real test sets
    evals = ["Random 80/20 split of KDDTrain+", "KDDTest+", "KDDTest-21"]
    g = per_seed.groupby(["evaluation", "model"])["accuracy"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.2
    for i, n in enumerate(names):
        m = [g.loc[(e, n), "mean"] * 100 for e in evals]
        s = [np.nan_to_num(g.loc[(e, n), "std"]) * 100 for e in evals]
        x = np.arange(3) + (i - 1.5) * w
        ax.bar(x, m, w, yerr=s, color=MODEL_COLOURS[n], label=n, edgecolor=INK, linewidth=0.6, capsize=2)
        for xi, v, e in zip(x, m, s):
            ax.text(xi, v + e + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(3), ["Random split\n(same file)", "KDDTest+\n(official test)", "KDDTest-21\n(hardest records)"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("The same models look near-perfect on a random split")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(); fig.savefig(FIG / "fig1_random_split_vs_test.png"); plt.close(fig)

    # Fig 2: share flagged by attack family
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, n in enumerate(names):
        d = cat[cat.model == n].set_index("category").loc[CATEGORY_ORDER]
        x = np.arange(5) + (i - 1.5) * w
        ax.bar(x, d["flagged as attack (mean)"] * 100, w, color=MODEL_COLOURS[n], label=n,
               edgecolor=INK, linewidth=0.6)
    ax.set_xticks(np.arange(5), [f"{c}\n(false alarms)" if c == "Normal" else c for c in CATEGORY_ORDER])
    ax.set_ylabel("Records flagged as attack (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Floods and scans are caught; break-ins (R2L, U2R) mostly are not")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig2_detection_by_family.png"); plt.close(fig)

    # Fig 3: seen vs unseen attack types
    fig, ax = plt.subplots(figsize=(8, 4.2))
    s = seen.set_index("model").loc[names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, s["detected (seen)"] * 100, 0.36, color=OLIVE, edgecolor=INK, linewidth=0.6,
           label="attack types seen in training")
    ax.bar(x + 0.18, s["detected (unseen)"] * 100, 0.36, color=RUST, edgecolor=INK, linewidth=0.6,
           label="new attack types (test only)")
    for xi, a, b in zip(x, s["detected (seen)"] * 100, s["detected (unseen)"] * 100):
        ax.text(xi - 0.18, a + 1.5, f"{a:.0f}", ha="center", fontsize=9)
        ax.text(xi + 0.18, b + 1.5, f"{b:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, [n.replace(" (MLP)", "\n(MLP)") for n in names])
    ax.set_ylabel("Attacks detected (%)")
    ax.set_ylim(0, 105)
    ax.set_title("New kinds of attack are much harder to detect")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig3_seen_vs_unseen.png"); plt.close(fig)

    # Fig 4: five-class confusion matrix (row-normalised)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#bfdbfe", RUST, "#0b2a66"])
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{norm[i, j] * 100:.0f}%\n({cm[i, j]:,})", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(5), CATEGORY_ORDER); ax.set_yticks(range(5), CATEGORY_ORDER)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Five-class model on KDDTest+ (class-balanced)")
    fig.tight_layout(); fig.savefig(FIG / "fig4_confusion_5class.png"); plt.close(fig)

    # Fig 5: ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for n in names:
        fpr, tpr, _ = roc_curve(yt, scores[(n, 0, "KDDTest+")])
        ax.plot(fpr * 100, tpr * 100, color=MODEL_COLOURS[n] if n != "Logistic Regression" else "#8a94a3",
                lw=2, label=f"{n} (AUC {roc_auc_score(yt, scores[(n, 0, 'KDDTest+')]):.3f})")
    ax.axvline(5, color=INK, ls=":", lw=1)
    ax.text(5.5, 5, "5% false alarms", fontsize=8)
    ax.set_xlabel("False alarm rate (%)"); ax.set_ylabel("Detection rate (%)")
    ax.set_xlim(0, 40)
    ax.set_title("Detection vs false alarms (KDDTest+)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig5_roc.png"); plt.close(fig)

    # Fig 6: feature importance
    top = fi.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh(top["feature"], top["importance (F1 drop)"], xerr=top["sd"], color=RUST, edgecolor=INK,
            linewidth=0.6)
    ax.set_xlabel("Drop in F1 when the feature is shuffled")
    ax.set_title(f"What the {DEPLOYED} model relies on")
    fig.tight_layout(); fig.savefig(FIG / "fig6_feature_importance.png"); plt.close(fig)


if __name__ == "__main__":
    main()
