"""The three candidate models, all using the same alternative features."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import CATEGORICAL, NUMERIC, RISK_DIRECTION

SEED = 42

# Direction rules stop odd results, such as a higher income making somebody's
# score worse. Categories (0) have no direction.
HOMES = ["MORTGAGE", "OTHER", "OWN", "RENT"]
PURPOSES = ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
DIRECTIONS = [RISK_DIRECTION[f] for f in NUMERIC] + [0] * len(HOMES + PURPOSES)


def _encode(scale: bool) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler() if scale else "passthrough", NUMERIC),
            (
                "category",
                OneHotEncoder(categories=[HOMES, PURPOSES], sparse_output=False),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def candidates() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [("encode", _encode(scale=True)), ("model", LogisticRegression(max_iter=1000))]
        ),
        "Random Forest": Pipeline(
            [
                ("encode", _encode(scale=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=5,
                        monotonic_cst=DIRECTIONS,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("encode", _encode(scale=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.06,
                        max_iter=250,
                        monotonic_cst=DIRECTIONS,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }
