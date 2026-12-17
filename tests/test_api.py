from joblib import dump
import numpy as np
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


def test_classify_routes_uncertain_scores_to_human_review(tmp_path, monkeypatch):
    class Model:
        classes_ = ["outpatient", "inpatient"]

        def predict_proba(self, rows):
            return np.array([[.54, .46]])

    artifact = tmp_path / "claims_model.joblib"
    artifact.touch()
    monkeypatch.setattr(app, "MODEL_PATH", artifact)
    monkeypatch.setattr(app, "load", lambda _: Model())

    response = TestClient(app.app).post("/classify", json={
        "description": "Synthetic outpatient claim"
    })
    assert response.status_code == 200
    assert response.json()["route"] == "human_review"


def test_classify_uses_serialized_training_pipeline(tmp_path, monkeypatch):
    from train import build_pipeline, make_dataset

    data = make_dataset()
    model = build_pipeline().fit(data["description"], data["category"])
    artifact = tmp_path / "claims_model.joblib"
    dump(model, artifact)
    monkeypatch.setattr(app, "MODEL_PATH", artifact)

    description = data["description"].iloc[0]
    response = TestClient(app.app).post("/classify", json={"description": description})
    assert response.status_code == 200
    assert response.json()["category"] == model.predict([description])[0]


def test_classify_auto_triages_at_confidence_threshold(tmp_path, monkeypatch):
    class Model:
        classes_ = ["outpatient", "inpatient"]

        def predict_proba(self, rows):
            return np.array([[.55, .45]])

    artifact = tmp_path / "claims_model.joblib"
    artifact.touch()
    monkeypatch.setattr(app, "MODEL_PATH", artifact)
    monkeypatch.setattr(app, "load", lambda _: Model())
    response = TestClient(app.app).post("/classify", json={
        "description": "Synthetic outpatient claim"
    })
    assert response.status_code == 200
    assert response.json()["route"] == "auto_triage"


def test_classify_rejects_whitespace_only_description():
    response = TestClient(app.app).post("/classify", json={"description": " \t" * 5})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "description"]
