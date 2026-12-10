from joblib import dump
from fastapi.testclient import TestClient

import app


def test_model_directory_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path)
    client = TestClient(app.app)
    assert client.get("/health").json()["model_loaded"] is False
    response = client.post("/classify", json={"description": "Synthetic outpatient claim"})
    assert response.status_code == 503


def test_health_detects_artifact_created_after_startup(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    monkeypatch.setattr(app, "MODEL_PATH", model_path)
    client = TestClient(app.app)

    assert client.get("/health").json()["model_loaded"] is False
    dump({}, model_path)
    assert client.get("/health").json()["model_loaded"] is True


def test_classify_rejects_description_shorter_than_eight_characters():
    response = TestClient(app.app).post("/classify", json={"description": "short"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "description"]
