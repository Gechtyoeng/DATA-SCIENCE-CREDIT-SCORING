"""Measurements used to compare models and check the final score."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .scorecard import BANDS, BASE_SCORE, band_for, probability_to_score


def metrics(y_true, probability, threshold: float) -> dict:
    flagged = np.asarray(probability) >= threshold
    return {
        "roc_auc": roc_auc_score(y_true, probability),
        "precision": precision_score(y_true, flagged),
        "recall": recall_score(y_true, flagged),
        "f1": f1_score(y_true, flagged),
        "brier": brier_score_loss(y_true, probability),
    }


def band_table(y_true, probability) -> list[dict]:
    """Does a better band really mean fewer defaults?"""
    df = pd.DataFrame({"default": np.asarray(y_true), "p": np.asarray(probability)})
    df["band"] = [band_for(s)["key"] for s in probability_to_score(df["p"])]
    rows = []
    for lowest, key, name, _ in BANDS:
        group = df[df["band"] == key]
        rows.append(
            {
                "key": key,
                "name": name,
                "lowest_score": lowest,
                "borrowers": len(group),
                "predicted_default": float(group["p"].mean()) if len(group) else None,
                "actual_default": float(group["default"].mean()) if len(group) else None,
            }
        )
    return rows


def age_check(age, y_true, probability) -> list[dict]:
    """Compare how good borrowers of different ages are treated."""
    df = pd.DataFrame(
        {
            "group": pd.cut(np.asarray(age), [17, 25, 35, 65], labels=["18-25", "26-35", "36-65"]),
            "default": np.asarray(y_true),
            "p": np.asarray(probability),
        }
    )
    df["flagged"] = np.round(probability_to_score(df["p"])) < BASE_SCORE
    rows = []
    for name, group in df.groupby("group", observed=True):
        repaid = group[group["default"] == 0]
        rows.append(
            {
                "group": str(name),
                "borrowers": len(group),
                "actual_default": float(group["default"].mean()),
                "good_borrowers_flagged": float(repaid["flagged"].mean()),
            }
        )
    return rows
