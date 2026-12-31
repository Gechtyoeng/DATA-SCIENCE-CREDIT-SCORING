import pytest
from fastapi.testclient import TestClient

import main
from src.train import MODEL_PATH
from src.train import main as train

from .test_pipeline import BORROWER


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        train()
    return TestClient(main.app)


def test_assess(client):
    body = client.post("/api/assess", json=BORROWER).json()
    assert 300 <= body["score"] <= 850
    assert body["band"]["name"]
    assert body["unusual_values"] == []


def test_what_if_agrees_with_assess(client):
    score = client.post("/api/assess", json=BORROWER).json()["score"]
    points = client.post("/api/what-if", json=BORROWER).json()
    assert next(p for p in points if p["loan_amnt"] == BORROWER["loan_amnt"])["score"] == score


@pytest.mark.parametrize(
    "change", [{"person_income": 0}, {"loan_amnt": -5}, {"loan_intent": "HOLIDAY"}]
)
def test_bad_input_is_refused(client, change):
    assert client.post("/api/assess", json={**BORROWER, **change}).status_code == 422


def test_unusual_income_is_reported(client):
    body = client.post("/api/assess", json={**BORROWER, "person_income": 3_000}).json()
    assert body["unusual_values"] == ["person_income"]


def test_clear_error_without_a_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.joblib")
    response = client.post("/api/assess", json=BORROWER)
    assert response.status_code == 503
    assert "src.train" in response.json()["detail"]


def test_report_and_scale(client):
    assert client.get("/api/report").json()["best_model"]
    assert client.get("/api/scale").json()["bands"][0]["key"] == "low"
