"""Turn a default probability into a score, a risk band and clear reasons."""
from itertools import combinations
from math import factorial, log

import numpy as np
import pandas as pd

from .feature_engineering import INPUTS, build_features

MIN_SCORE, MAX_SCORE = 300, 850
BASE_SCORE = 600  # the score when 4 borrowers repay for every 1 who defaults
BASE_ODDS = 4
POINTS_TO_DOUBLE_ODDS = 40
FACTOR = POINTS_TO_DOUBLE_ODDS / log(2)

# (lowest score, key, name, suggested next step)
BANDS = [
    (650, "low", "Low risk", "Suitable for a standard review"),
    (600, "moderate", "Moderate risk", "Check the documents before deciding"),
    (550, "high", "High risk", "Needs a full review by a loan officer"),
    (300, "very_high", "Very high risk", "Consider a smaller loan or more support"),
]


def probability_to_score(probability) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    score = BASE_SCORE + FACTOR * (np.log((1 - p) / p) - log(BASE_ODDS))
    return np.clip(score, MIN_SCORE, MAX_SCORE)


def band_for(score: float) -> dict:
    # Uses the rounded score, so the band always agrees with the number shown.
    for lowest, key, name, action in BANDS:
        if round(score) >= lowest:
            return {"key": key, "name": name, "action": action}
    raise ValueError(f"Score {score} is below {MIN_SCORE}")


def score_borrowers(model, borrowers: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    probability = model.predict_proba(build_features(borrowers))[:, 1]
    return probability, probability_to_score(probability)


def explain(model, borrower: dict, typical: dict) -> dict:
    """Share the gap between this borrower and a typical one across the inputs.

    These are exact Shapley values. We score every mix of "this borrower" and
    "typical borrower" values (2^5 = 32 mixes) and average how much each input
    moves the score. The points always add up to the full gap.
    """
    n = len(INPUTS)
    mixes = [frozenset(c) for size in range(n + 1) for c in combinations(INPUTS, size)]
    rows = pd.DataFrame(
        [{f: (borrower if f in mix else typical)[f] for f in INPUTS} for mix in mixes]
    )
    _, scores = score_borrowers(model, rows)
    score_of = dict(zip(mixes, scores))

    reasons = []
    for feature in INPUTS:
        points = 0.0
        for mix in mixes:
            if feature in mix:
                continue
            weight = factorial(len(mix)) * factorial(n - len(mix) - 1) / factorial(n)
            points += weight * (score_of[mix | {feature}] - score_of[mix])
        reasons.append({"feature": feature, "points": float(points)})
    reasons.sort(key=lambda r: abs(r["points"]), reverse=True)
    return {"typical_score": float(score_of[frozenset()]), "reasons": reasons}
