"""Credit scoring API.  Run with:  uvicorn main:app --reload"""
import json
from functools import lru_cache
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.preprocessing import ROOT
from src.scorecard import BANDS, MAX_SCORE, MIN_SCORE, band_for, explain, score_borrowers
from src.train import MODEL_PATH, REPORT_PATH

WEB_BUILD = ROOT / "web" / "dist"
MIN_LOAN, MAX_LOAN = 500, 35_000  # the loan sizes found in the training data

app = FastAPI(title="Alternative Credit Scoring API")


class Borrower(BaseModel):
    person_income: float = Field(ge=1_000, le=1_000_000, description="Yearly income in USD")
    person_emp_length: float = Field(ge=0, le=50, description="Years in work")
    loan_amnt: float = Field(ge=MIN_LOAN, le=MAX_LOAN, description="Loan amount in USD")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    loan_intent: Literal[
        "EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"
    ]


@lru_cache
def saved_model() -> dict:
    return joblib.load(MODEL_PATH)


def get_model() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(503, "The model is not trained yet. Run: python -m src.train")
    return saved_model()


def unusual_values(borrower: dict, limits: dict) -> list[str]:
    """Name the inputs that the model saw very rarely, so its answer is weaker."""
    return [
        f
        for f, limit in limits.items()
        if not limit["usual_low"] <= borrower[f] <= limit["usual_high"]
    ]


@app.post("/api/assess")
def assess(borrower: Borrower) -> dict:
    saved, values = get_model(), borrower.model_dump()
    probability, score = score_borrowers(saved["model"], pd.DataFrame([values]))
    return {
        "score": round(float(score[0])),
        "default_probability": float(probability[0]),
        "band": band_for(score[0]),
        "typical_borrower": saved["typical"],
        "unusual_values": unusual_values(values, saved["limits"]),
        **explain(saved["model"], values, saved["typical"]),
    }


@app.post("/api/what-if")
def what_if(borrower: Borrower) -> list[dict]:
    """Score the same borrower across different loan amounts."""
    amounts = np.arange(MIN_LOAN, MAX_LOAN + 1, 500)
    rows = pd.DataFrame([borrower.model_dump()] * len(amounts)).assign(loan_amnt=amounts)
    probability, scores = score_borrowers(get_model()["model"], rows)
    return [
        {
            "loan_amnt": int(a),
            "score": round(float(s)),
            "default_probability": float(p),
            "band": band_for(s),
        }
        for a, p, s in zip(amounts, probability, scores)
    ]


@app.get("/api/report")
def report() -> dict:
    if not REPORT_PATH.exists():
        raise HTTPException(503, "There is no report yet. Run: python -m src.train")
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


@app.get("/api/scale")
def scale() -> dict:
    return {
        "min": MIN_SCORE,
        "max": MAX_SCORE,
        "bands": [{"from": low, "key": key, "name": name} for low, key, name, _ in BANDS],
    }


if WEB_BUILD.exists():
    app.mount("/", StaticFiles(directory=WEB_BUILD, html=True), name="web")
