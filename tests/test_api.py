"""Тесты HTTP-сервиса: загрузка модели, предсказание, валидация запроса."""

from fastapi.testclient import TestClient

from service.api import app

VALID = {
    "Pregnancies": 6, "Glucose": 148.0, "BloodPressure": 72.0, "SkinThickness": 35.0,
    "Insulin": 169.0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50,
}


def test_health_reports_model() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"].endswith(".joblib")


def test_predict_returns_probability() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk"] <= 1.0
    assert body["label"] in (0, 1)
    assert body["threshold"] == 0.5


def test_predict_rejects_out_of_range() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={**VALID, "Glucose": 500.0})
    assert response.status_code == 422
    assert "detail" in response.json()
