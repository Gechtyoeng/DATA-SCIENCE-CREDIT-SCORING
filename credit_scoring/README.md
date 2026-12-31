# Alternative credit scoring: expanded version

A web app that estimates a borrower's default risk **without using credit history**. It gives a
score from 300 to 850, explains the score, and shows how it changes with the loan amount.

## Run it

You need Python 3.11+ and Node.js 20.19+ (or 22.12+). Run everything from this `credit_scoring` folder.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                # trains and saves the model

cd web && npm install && npm run build && cd ..
uvicorn main:app
```

Open http://127.0.0.1:8000. The API documentation is at http://127.0.0.1:8000/docs.

To work on the interface, keep `uvicorn main:app --reload` running and start `npm run dev` inside
`web` in a second terminal. Run the tests with `pytest`.

## Team project and expansion

| Original team project | Added in this fork |
|---|---|
| Data exploration, cleaning and feature notebooks | The cleaning rules as reusable, tested code, plus duplicate removal |
| Logistic Regression, Decision Tree, Random Forest | A fair comparison with cross-validation and Gradient Boosting |
| Gradio demo (kept in `legacy/`) | FastAPI service and React interface |
| | Score, risk bands, reasons and loan amount explorer |
| | Calibration check, age fairness check and automated tests |

## Why the accuracy is lower than the original

The original Random Forest used the lender's loan grade, the interest rate and past defaults. A
person with no credit history has none of these, so this version leaves them out. It is a harder
problem and a lower but more honest result. The two results are not directly comparable.

| Model | Cross-validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.784 | 0.787 |
| Random Forest | 0.821 | 0.819 |
| **Gradient Boosting (used)** | **0.842** | **0.840** |

The tree models follow direction rules: a higher income can never lower a score, and a bigger loan
can never raise it. A Random Forest without these rules reached 0.851, but we prefer results that
make sense and can be explained.

## How the score works

1. The model estimates the chance of default.
2. That chance becomes a score. 600 means 4 borrowers repay for each 1 who defaults, and every 40
   extra points doubles those odds.
3. Shapley values split the gap between this borrower and a typical one across the five inputs. The
   points always add up to the full gap.

| Band | Score | Predicted default | Actual default (test data) |
|---|---|---:|---:|
| Low risk | 650 to 850 | 4.9% | 5.9% |
| Moderate risk | 600 to 649 | 14.6% | 14.9% |
| High risk | 550 to 599 | 26.4% | 23.6% |
| Very high risk | 300 to 549 | 85.8% | 85.5% |

## Known limits

- **The data may be partly artificial.** All 2,160 renters who borrowed more than 31% of their
  yearly income defaulted. This makes the score drop suddenly at that point.
- **It is not Cambodian data.** The original notebooks relabelled housing as land titles and rescaled
  incomes. This version uses the original values instead, because relabelling adds no local
  information.
- **Refused applicants are missing.** The data only covers people who received a loan.
- This is a student project and must not be used for real lending decisions.

## Folders

```text
src/preprocessing.py         cleaning rules
src/feature_engineering.py   which facts the model may use, and why
src/model.py                 the three models
src/scorecard.py             score, bands and reasons
src/evaluation.py            metrics, calibration and age check
src/train.py                 trains, compares and saves
main.py                      API
web/                         React interface
tests/                       automated tests
notebooks/                   original team analysis
```
