"""Load and clean the raw loan data (same rules as notebooks/data_cleaning.ipynb)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "credit_risk_dataset.csv"

MIN_AGE, MAX_AGE = 18, 65
MIN_WORKING_AGE = 15


def load_raw(path: Path = RAW_DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unrealistic, incomplete and repeated records."""
    df = df[df["person_age"].between(MIN_AGE, MAX_AGE)]
    df = df[df["person_emp_length"].notna()]
    df = df[df["person_age"] - df["person_emp_length"] >= MIN_WORKING_AGE]
    # Repeated rows could land in both train and test and inflate the results.
    return df.drop_duplicates().reset_index(drop=True)
