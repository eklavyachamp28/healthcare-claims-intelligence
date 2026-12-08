from fastapi.testclient import TestClient

import app


def test_model_directory_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path)
    client = TestClient(app.app)
    assert client.get("/health").json()["model_loaded"] is False
    response = client.post("/classify", json={"description": "Synthetic outpatient claim"})
    assert response.status_code == 503
