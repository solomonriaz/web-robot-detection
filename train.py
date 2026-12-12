"""Detect web robots from session behaviour in server logs.

    python scripts/download.py && python train.py

Writes metrics.json; every number in the README comes from it.
"""

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 5


def signed_log(x):
    """log1p that keeps the sign, so negative sentinels stay finite."""
    return np.sign(x) * np.log1p(np.abs(x))


def report(y, score) -> dict:
    fpr, tpr, thresholds = roc_curve(y, score)
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "recall_at_1pct_fpr": round(float(np.interp(0.01, fpr, tpr)), 4),
        "recall_at_0.1pct_fpr": round(float(np.interp(0.001, fpr, tpr)), 4),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "simple_features.csv")
    y = df.pop("ROBOT").to_numpy()
    X = df.drop(columns=["ID"])
    tr, te = train_test_split(np.arange(len(X)), test_size=0.25, random_state=SEED, stratify=y)
    metrics: dict = {
        "data": {
            "sessions": int(len(X)),
            "robot_share": round(float(y.mean()), 4),
            "features": int(X.shape[1]),
            "test_sessions": int(len(te)),
            "sessions_with_missing_features": int(X.isna().any(axis=1).sum()),
        }
    }

    metrics["baseline_majority"] = report(y[te], np.zeros(len(te)))
    # One-feature baselines a hand rule might use.
    for col in ["NIGHT", "UNASSIGNED", "NUMBER_OF_REQUESTS"]:
        metrics[f"baseline_rule_{col.lower()}"] = report(y[te], X[col].fillna(0).to_numpy()[te])

    # Three features are missing for one-request sessions (no spread to
    # measure); the linear model gets 0 plus a "was missing" flag.
    logistic = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
        FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=5000)
    ).fit(X.iloc[tr], y[tr])
    metrics["logistic_regression"] = report(y[te], logistic.predict_proba(X.iloc[te])[:, 1])

    boosted = HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.05, early_stopping=True, random_state=SEED
    ).fit(X.iloc[tr], y[tr])
    score = boosted.predict_proba(X.iloc[te])[:, 1]
    metrics["gradient_boosting"] = report(y[te], score)

    # Short sessions are where a detector has to decide quickly.
    for name, mask in [
        ("sessions_up_to_3_requests", X["NUMBER_OF_REQUESTS"].to_numpy()[te] <= 3),
        ("sessions_over_3_requests", X["NUMBER_OF_REQUESTS"].to_numpy()[te] > 3),
    ]:
        metrics[f"gradient_boosting_{name}"] = {
            "sessions": int(mask.sum()),
            "robot_share": round(float(y[te][mask].mean()), 4),
            **report(y[te][mask], score[mask]),
        }

    imp = permutation_importance(
        boosted, X.iloc[te], y[te], scoring="average_precision", n_repeats=5, random_state=SEED
    )
    order = np.argsort(-imp.importances_mean)[:8]
    metrics["top_features_pr_auc_drop"] = {
        X.columns[i]: round(float(imp.importances_mean[i]), 4) for i in order
    }

    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
