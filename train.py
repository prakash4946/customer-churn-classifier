"""Train churn classifier; compare class weighting and pick a threshold.

Usage:  python3 train.py   (writes results.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import add_features, generate_customers, stratified_split
from src.model import LogisticRegressionGD, StandardScaler, classification_metrics


def best_f1_threshold(y_true, scores):
    """Scan thresholds on the training scores to maximise F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.15, 0.86, 0.01):
        m = classification_metrics(y_true, scores, threshold=float(t))
        if m["f1"] > best_f1:
            best_t, best_f1 = float(t), m["f1"]
    return round(best_t, 2), best_f1


def main() -> dict:
    frame = generate_customers(n=5000, seed=42)
    train, test = stratified_split(frame)
    X_train_raw = add_features(train)
    feature_names = list(X_train_raw.columns)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw.to_numpy())
    X_test = scaler.transform(add_features(test).to_numpy())
    y_train, y_test = train["churn"].to_numpy(), test["churn"].to_numpy()

    weighted = LogisticRegressionGD(class_weight="balanced").fit(X_train, y_train)
    unweighted = LogisticRegressionGD(class_weight=None).fit(X_train, y_train)
    threshold, _ = best_f1_threshold(y_train, weighted.predict_proba(X_train))

    test_scores = weighted.predict_proba(X_test)
    results = {
        "data": "synthetic (generated in src/data.py, seed=42)",
        "n_total": int(len(frame)), "n_train": int(len(train)), "n_test": int(len(test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "churn_rate_test": round(float(y_test.mean()), 4),
        "features": feature_names,
        "final_weighted_train_loss": round(weighted.loss_history_[-1], 4),
        "chosen_threshold_from_train_f1": threshold,
        "test_metrics_weighted_at_0.5": classification_metrics(y_test, test_scores, 0.5),
        "test_metrics_weighted_at_chosen_threshold":
            classification_metrics(y_test, test_scores, threshold),
        "test_metrics_unweighted_at_0.5":
            classification_metrics(y_test, unweighted.predict_proba(X_test), 0.5),
        "top_coefficients": sorted(
            ({"feature": n, "coefficient": round(float(c), 3)}
             for n, c in zip(feature_names, weighted.coef_)),
            key=lambda r: abs(r["coefficient"]), reverse=True)[:6],
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    m = results["test_metrics_weighted_at_chosen_threshold"]
    u = results["test_metrics_unweighted_at_0.5"]
    print(f"churn rate={results['churn_rate_test']:.1%}  threshold={threshold}")
    print(f"weighted:   AUC={m['roc_auc']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} F1={m['f1']:.3f}")
    print(f"unweighted: AUC={u['roc_auc']:.4f} P={u['precision']:.3f} "
          f"R={u['recall']:.3f} F1={u['f1']:.3f}")
    print(f"wrote {out.name}")
    return results


if __name__ == "__main__":
    main()
