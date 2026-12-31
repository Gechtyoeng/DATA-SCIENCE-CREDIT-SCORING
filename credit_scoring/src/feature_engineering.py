"""Choose what the model is allowed to know about a borrower.

The project is about people WITHOUT a credit history, so the model only uses
facts such a person can give. These columns are left out on purpose:

- loan_grade, loan_int_rate: a lender's own risk opinion, set after an assessment
- cb_person_default_on_file, cb_person_cred_hist_length: need a credit history
- person_age: used only to check fairness, never to score someone
"""
import pandas as pd

TARGET = "loan_status"
INPUTS = [
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "person_home_ownership",
    "loan_intent",
]
NUMERIC = ["person_income", "person_emp_length", "loan_amnt", "loan_to_income"]
CATEGORICAL = ["person_home_ownership", "loan_intent"]

# Direction each number may push default risk: -1 lowers it, 1 raises it.
RISK_DIRECTION = {
    "person_income": -1,
    "person_emp_length": -1,
    "loan_amnt": 1,
    "loan_to_income": 1,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df[INPUTS].copy()
    features["loan_to_income"] = features["loan_amnt"] / features["person_income"]
    return features[NUMERIC + CATEGORICAL]
