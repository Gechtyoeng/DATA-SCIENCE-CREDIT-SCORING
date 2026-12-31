import pandas as pd
import pytest

from src.feature_engineering import INPUTS, build_features
from src.preprocessing import clean, load_raw
from src.scorecard import band_for, explain, probability_to_score, score_borrowers
from src.train import MODEL_PATH, main

BORROWER = {
    "person_income": 42_000,
    "person_emp_length": 3,
    "loan_amnt": 6_000,
    "person_home_ownership": "RENT",
    "loan_intent": "EDUCATION",
}


@pytest.fixture(scope="session")
def saved():
    import joblib

    if not MODEL_PATH.exists():
        main()
    return joblib.load(MODEL_PATH)


def test_cleaning_removes_bad_rows():
    df = clean(load_raw())
    assert df.duplicated().sum() == 0
    assert df["person_age"].between(18, 65).all()
    assert df["person_emp_length"].notna().all()


def test_model_never_sees_credit_history_or_age():
    columns = set(build_features(clean(load_raw()).head()).columns)
    blocked = {
        "loan_grade",
        "loan_int_rate",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
        "person_age",
    }
    assert not columns & blocked


def test_score_scale():
    assert probability_to_score(0.2) == pytest.approx(600)
    assert probability_to_score(1 / 9) == pytest.approx(640)  # odds double from 4:1 to 8:1
    assert probability_to_score(0.0) == 850
    assert probability_to_score(1.0) == 300


@pytest.mark.parametrize(
    "score, key", [(850, "low"), (650, "low"), (649, "moderate"), (599, "high"), (300, "very_high")]
)
def test_bands(score, key):
    assert band_for(score)["key"] == key


def test_reasons_add_up_to_the_score(saved):
    _, score = score_borrowers(saved["model"], pd.DataFrame([BORROWER]))
    result = explain(saved["model"], BORROWER, saved["typical"])
    total = result["typical_score"] + sum(r["points"] for r in result["reasons"])
    assert total == pytest.approx(score[0])
    assert {r["feature"] for r in result["reasons"]} == set(INPUTS)


def test_a_typical_borrower_has_no_reasons(saved):
    result = explain(saved["model"], saved["typical"], saved["typical"])
    assert all(r["points"] == pytest.approx(0) for r in result["reasons"])


@pytest.mark.parametrize(
    "field, values, better",
    [
        ("person_income", range(10_000, 150_000, 5_000), "up"),
        ("person_emp_length", range(0, 20), "up"),
        ("loan_amnt", range(500, 35_000, 500), "down"),
    ],
)
def test_scores_move_in_a_sensible_direction(saved, field, values, better):
    rows = pd.DataFrame([{**BORROWER, field: v} for v in values])
    _, scores = score_borrowers(saved["model"], rows)
    steps = pd.Series(scores).diff().dropna()
    assert (steps >= -1e-9).all() if better == "up" else (steps <= 1e-9).all()
