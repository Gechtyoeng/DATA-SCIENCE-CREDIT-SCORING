"""Train, compare and save the model.  Run with:  python -m src.train"""
import json

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .evaluation import age_check, band_table, metrics
from .feature_engineering import CATEGORICAL, INPUTS, TARGET, build_features
from .model import SEED, candidates
from .preprocessing import ROOT, clean, load_raw

MODEL_PATH = ROOT / "outputs" / "models" / "alternative_model.joblib"
REPORT_PATH = ROOT / "outputs" / "reports" / "alternative_model_report.json"
FLAG_AT = 0.2  # a 20% default chance equals a score of 600


def typical_borrower(train: pd.DataFrame) -> dict:
    return {
        f: train[f].mode()[0] if f in CATEGORICAL else float(train[f].median()) for f in INPUTS
    }


def renter_jump(df: pd.DataFrame, ratio: float = 0.31) -> dict:
    """Almost no real dataset has a group where everybody defaults. This one does."""
    renters = df[df["person_home_ownership"] == "RENT"]
    group = renters[renters["loan_amnt"] / renters["person_income"] > ratio]
    return {"ratio": ratio, "borrowers": len(group), "defaulted": int(group[TARGET].sum())}


def main() -> dict:
    raw = load_raw()
    df = clean(raw)
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    X_train, y_train = build_features(train), train[TARGET]
    X_test, y_test = build_features(test), test[TARGET]

    # Pick the winner with cross-validation on the training data only.
    # The test data plays no part in the choice.
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    comparison, fitted = [], {}
    for name, model in candidates().items():
        cv = cross_val_score(clone(model), X_train, y_train, cv=folds, scoring="roc_auc")
        fitted[name] = model.fit(X_train, y_train)
        probability = model.predict_proba(X_test)[:, 1]
        comparison.append(
            {
                "name": name,
                "cv_roc_auc": float(cv.mean()),
                "cv_spread": float(cv.std()),
                **{k: float(v) for k, v in metrics(y_test, probability, FLAG_AT).items()},
            }
        )
        print(comparison[-1])

    best = max(comparison, key=lambda row: row["cv_roc_auc"])["name"]
    model = fitted[best]
    probability = model.predict_proba(X_test)[:, 1]

    report = {
        "best_model": best,
        "rows_raw": len(raw),
        "rows_clean": len(df),
        "rows_test": len(test),
        "default_rate": float(df[TARGET].mean()),
        "flag_at": FLAG_AT,
        "models": comparison,
        "bands": band_table(y_test, probability),
        "data_warning": renter_jump(df),
        "age_check": age_check(test["person_age"], y_test, probability),
    }
    limits = {
        f: {
            "usual_low": float(train[f].quantile(0.01)),
            "usual_high": float(train[f].quantile(0.99)),
            "max": float(train[f].max()),
        }
        for f in INPUTS
        if f not in CATEGORICAL
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "typical": typical_borrower(train), "limits": limits}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Best model: {best}. Saved to {MODEL_PATH.relative_to(ROOT)}")
    return report


if __name__ == "__main__":
    main()
