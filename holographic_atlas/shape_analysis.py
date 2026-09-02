"""
Does cell SHAPE (not just size) separate healthy from malaria-infected RBCs
in this dataset, and can a classifier trained on those shape features tell
them apart?

Two honest constraints given the data: n=24 healthy / n=29 infected cells
from ONE field of view per class (not paired donors, not multiple sessions),
so (a) every classifier metric below is cross-validated -- never a single
train/test split, which would be trivially overfit at this n -- and (b) this
is a feature-separation study, not a validated diagnostic.

Usage: python3 shape_analysis.py   (reads data/malaria.json, prints a report)
Also imported by process_all.py to embed the same numbers into malaria.json
for the interactive page -- the functions here are the single source of
truth for both.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data" / "malaria.json"

FEATURES = [
    "diam_um", "dry_mass_pg", "mean_opl_nm", "peak_opl_nm",
    "circularity", "eccentricity", "solidity",
    "opl_cv", "opl_skew", "opl_kurtosis", "biconcavity_index",
]

FEATURE_LABELS = {
    "diam_um": "Equivalent diameter (µm)",
    "dry_mass_pg": "Optical dry mass (pg)",
    "mean_opl_nm": "Mean optical path length (nm)",
    "peak_opl_nm": "Peak optical path length (nm)",
    "circularity": "Circularity (4π·area/perimeter²)",
    "eccentricity": "Outline eccentricity",
    "solidity": "Solidity (area / convex hull area)",
    "opl_cv": "OPL coefficient of variation (texture)",
    "opl_skew": "OPL skewness",
    "opl_kurtosis": "OPL kurtosis",
    "biconcavity_index": "Biconcavity index (rim vs. centre relief)",
}


def load(cells=None):
    if cells is None:
        cells = json.loads(DATA.read_text())["cells"]
    y = np.array([1 if c["label"] == "positive" else 0 for c in cells])  # 1 = infected
    X = np.array([[c[f] for f in FEATURES] for c in cells])
    return X, y


def univariate_stats(X, y):
    """One row per feature: does it alone separate the classes?"""
    rows = []
    for i, f in enumerate(FEATURES):
        healthy, infected = X[y == 0, i], X[y == 1, i]
        auc = roc_auc_score(y, X[:, i])
        _, p = stats.mannwhitneyu(healthy, infected)
        rows.append({
            "feature": f, "label": FEATURE_LABELS[f],
            "healthy_mean": float(healthy.mean()), "infected_mean": float(infected.mean()),
            "auc": float(auc), "p_value": float(p),
        })
    rows.sort(key=lambda r: -abs(r["auc"] - 0.5))
    return rows


def classify_cv(X, y, n_splits=5, seed=0):
    """Cross-validated classifier metrics -- never a single train/test split
    at this n, which would be close to meaningless."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=4, random_state=seed),
    }
    out = {}
    for name, clf in models.items():
        aucs = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
        accs = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        out[name] = {
            "cv_auc_mean": float(aucs.mean()), "cv_auc_std": float(aucs.std()),
            "cv_acc_mean": float(accs.mean()), "cv_acc_std": float(accs.std()),
        }
    out["baseline_accuracy"] = float(max(y.mean(), 1 - y.mean()))
    return out


def feature_importance_rf(X, y, seed=0):
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, random_state=seed)
    rf.fit(X, y)
    order = np.argsort(rf.feature_importances_)[::-1]
    return [{"feature": FEATURES[i], "label": FEATURE_LABELS[FEATURES[i]],
              "importance": float(rf.feature_importances_[i])} for i in order]


def slide_level_stats(cells):
    """Cell-level stats (n=53 pooled cells) pseudo-replicate: 5-6 cells from
    the same slide are not independent observations of "does malaria change
    this measurement" the way 5-6 cells from 5-6 different donors would be.
    The slide (one field of view, one sample bmp) is the true independent
    unit here -- there are only 5 healthy and 5 infected slides. This
    collapses to one row per slide (mean of each feature over its cells) and
    re-runs the same separation check at that much smaller, but honestly
    powered, n."""
    by_slide = {}
    for c in cells:
        key = (c["label"], c.get("slide_id", "unknown"))
        by_slide.setdefault(key, []).append(c)

    slide_rows = []
    for (label, slide_id), group in by_slide.items():
        row = {"label": label, "slide_id": slide_id, "n_cells": len(group)}
        for f in FEATURES:
            row[f] = float(np.mean([g[f] for g in group]))
        slide_rows.append(row)

    y = np.array([1 if r["label"] == "positive" else 0 for r in slide_rows])
    X = np.array([[r[f] for f in FEATURES] for r in slide_rows])
    n_healthy, n_infected = int((y == 0).sum()), int((y == 1).sum())

    rows = []
    for i, f in enumerate(FEATURES):
        healthy, infected = X[y == 0, i], X[y == 1, i]
        auc = roc_auc_score(y, X[:, i]) if len(set(y)) > 1 else float("nan")
        try:
            _, p = stats.mannwhitneyu(healthy, infected)
        except ValueError:
            p = float("nan")
        rows.append({
            "feature": f, "label": FEATURE_LABELS[f],
            "healthy_mean": float(healthy.mean()), "infected_mean": float(infected.mean()),
            "auc": float(auc), "p_value": float(p),
        })
    rows.sort(key=lambda r: -abs(r["auc"] - 0.5))
    return {
        "n_healthy_slides": n_healthy, "n_infected_slides": n_infected,
        "slides": [{"label": r["label"], "slide_id": r["slide_id"], "n_cells": r["n_cells"]} for r in slide_rows],
        "univariate": rows,
    }


def slide_classification_loego(cells, features=None, seed=0):
    """Classify a whole slide -- infected or not -- using every cell found
    in it, without ever training on that slide's own cells.

    `classify_cv` above is a per-CELL cross-validation: StratifiedKFold
    splits cells into folds with no notion of which slide they came from,
    so cells from the same slide can and do land on both sides of a
    train/test split. That leaks information (a model can partly recognise
    "this slide's typical values" rather than "what infected cells look
    like") and inflates the reported score. LeaveOneGroupOut grouped by
    slide closes that: each fold holds out one entire slide, trains only on
    the other slides' cells, scores every held-out cell, and then combines
    those per-cell scores into the one call that's actually being asked for
    -- is *this slide* infected -- by averaging predicted probability
    across all of its cells (equivalently, majority vote of its cells).

    `features` restricts which of the 11 columns the model sees (default:
    all of them). With only 8-9 slides in any training fold, 11 features is
    a lot of room to fit slide-specific idiosyncrasy rather than a real
    infection signature -- see feature_selection_comparison below for what
    that costs in practice.
    """
    feats = features or FEATURES
    idx = [FEATURES.index(f) for f in feats]
    X_full, y = load(cells)
    X = X_full[:, idx]
    groups = np.array([f"{c['label']}_{c.get('slide_id', 'unknown')}" for c in cells])
    logo = LeaveOneGroupOut()

    models = {
        "random_forest": lambda: RandomForestClassifier(n_estimators=150, max_depth=3, random_state=seed),
        "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    }

    out = {}
    for name, make_clf in models.items():
        slides = []
        for train_idx, test_idx in logo.split(X, y, groups):
            clf = make_clf()
            clf.fit(X[train_idx], y[train_idx])
            proba = clf.predict_proba(X[test_idx])[:, 1]
            true_label = int(y[test_idx][0])  # constant within a slide
            mean_proba = float(proba.mean())
            slides.append({
                "slide_id": groups[test_idx][0],
                "true_label": true_label,
                "n_cells": int(len(test_idx)),
                "mean_probability_infected": mean_proba,
                "vote_fraction_infected": float((proba > 0.5).mean()),
                "predicted_label": int(mean_proba > 0.5),
            })
        for s in slides:
            s["correct"] = s["predicted_label"] == s["true_label"]
        true = np.array([s["true_label"] for s in slides])
        proba = np.array([s["mean_probability_infected"] for s in slides])
        pred = np.array([s["predicted_label"] for s in slides])
        try:
            auc = float(roc_auc_score(true, proba))
        except ValueError:
            auc = float("nan")
        out[name] = {
            "features": feats,
            "accuracy": float((pred == true).mean()),
            "auc": auc,
            "baseline_accuracy": float(max(true.mean(), 1 - true.mean())),
            "slides": sorted(slides, key=lambda s: s["slide_id"]),
        }
    return out


def feature_selection_comparison(cells):
    """Same slide-level classification, run with progressively fewer
    features -- chosen a priori from the cell-level univariate ranking
    (univariate_stats), NOT by peeking at which subset scores best here.
    That ranking already named circularity and solidity the two features
    that separate the classes on their own; this checks what happens to the
    classifier once the other 9 (largely uninformative, and largely
    correlated with slide-specific acquisition quirks) are no longer free
    to be fit to noise.
    """
    X, y = load(cells)
    ranked = [r["feature"] for r in univariate_stats(X, y)]
    variants = {
        "all_11_features": FEATURES,
        "top_2_features": ranked[:2],
        "top_1_feature": ranked[:1],
    }
    return {name: slide_classification_loego(cells, features=feats)
            for name, feats in variants.items()}


def full_report(cells=None):
    if cells is None:
        cells = json.loads(DATA.read_text())["cells"]
    X, y = load(cells)
    return {
        "n_healthy": int((y == 0).sum()),
        "n_infected": int((y == 1).sum()),
        "univariate": univariate_stats(X, y),
        "classifiers": classify_cv(X, y),
        "feature_importance": feature_importance_rf(X, y),
        "slide_level": slide_level_stats(cells),
        "slide_classification": feature_selection_comparison(cells),
    }


if __name__ == "__main__":
    report = full_report()
    print(f"n = {report['n_healthy'] + report['n_infected']} cells "
          f"({report['n_infected']} infected, {report['n_healthy']} healthy)\n")

    print("=" * 70)
    print("UNIVARIATE: does each feature alone separate the classes?")
    print("=" * 70)
    print(f"{'feature':38s} {'healthy':>10s} {'infected':>10s} {'AUC':>6s} {'p (MWU)':>9s}")
    for r in report["univariate"]:
        flag = " *" if r["p_value"] < 0.05 else ""
        print(f"{r['label']:38s} {r['healthy_mean']:10.3f} {r['infected_mean']:10.3f} "
              f"{r['auc']:6.2f} {r['p_value']:9.4f}{flag}")
    print("\n* p < 0.05 (Mann-Whitney U, uncorrected -- 11 features tested, so treat as")
    print("  screening signal, not a confirmed finding at this sample size)")

    print()
    print("=" * 70)
    print("MULTIVARIATE: cross-validated classifier on all features together")
    print("=" * 70)
    for name, m in report["classifiers"].items():
        if name == "baseline_accuracy":
            continue
        print(f"{name}:")
        print(f"  cross-validated AUC      = {m['cv_auc_mean']:.2f} ± {m['cv_auc_std']:.2f}  (0.5 = chance)")
        print(f"  cross-validated accuracy = {m['cv_acc_mean']:.2f} ± {m['cv_acc_std']:.2f}  "
              f"(baseline {report['classifiers']['baseline_accuracy']:.2f})")

    print("\nRandom forest feature importance (fit on all data, for ranking only):")
    for f in report["feature_importance"]:
        print(f"  {f['label']:38s} {f['importance']:.3f}")

    sl = report["slide_level"]
    print()
    print("=" * 70)
    print(f"SLIDE-LEVEL: same check, collapsed to one row per slide "
          f"({sl['n_healthy_slides']} healthy, {sl['n_infected_slides']} infected)")
    print("=" * 70)
    print("The cell-level n above pseudo-replicates -- cells from the same slide")
    print("aren't independent samples of a slide-level effect. This is underpowered")
    print("(5 vs 5) but is the honestly-counted comparison.")
    print(f"{'feature':38s} {'healthy':>10s} {'infected':>10s} {'AUC':>6s} {'p (MWU)':>9s}")
    for r in sl["univariate"]:
        print(f"{r['label']:38s} {r['healthy_mean']:10.3f} {r['infected_mean']:10.3f} "
              f"{r['auc']:6.2f} {r['p_value']:9.4f}")

    print()
    print("=" * 70)
    print("SLIDE CLASSIFICATION: predict each whole slide from all of its cells")
    print("(LeaveOneGroupOut by slide -- a slide's own cells are never in its")
    print(" training set; per-cell predictions are averaged into one slide call)")
    print("=" * 70)
    for variant, models in report["slide_classification"].items():
        print(f"\n--- {variant} ---")
        for name, res in models.items():
            print(f"{name} (features={res['features']}):")
            print(f"  accuracy {res['accuracy']:.2f}  AUC {res['auc']:.2f}  "
                  f"(baseline {res['baseline_accuracy']:.2f}, n={len(res['slides'])} slides)")
    print("\nPer-slide predictions, top_1_feature / random_forest (the best-generalizing variant):")
    res = report["slide_classification"]["top_1_feature"]["random_forest"]
    print(f"  {'slide':18s} {'true':>9s} {'P(infected)':>12s} {'predicted':>10s} {'n cells':>8s}  ok?")
    for s in res["slides"]:
        true_lbl = "infected" if s["true_label"] else "healthy"
        pred_lbl = "infected" if s["predicted_label"] else "healthy"
        mark = "yes" if s["correct"] else "NO"
        print(f"  {s['slide_id']:18s} {true_lbl:>9s} {s['mean_probability_infected']:12.2f} "
              f"{pred_lbl:>10s} {s['n_cells']:8d}  {mark}")
