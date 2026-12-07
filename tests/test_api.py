from fastapi.testclient import TestClient
from api.main import app

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert "model_loaded" in response.json()

def test_invalid_api_request_rejected():
    with TestClient(app) as client:
        bad = {
            "concurrent_sessions": 400, "uplink_utilization": 60,
            "available_capacity": 0, "packet_loss": 9,
            "background_traffic": 100, "access_point_load": 50,
            "redundancy_available": 1, "exam_session": 1
        }
        response = client.post("/predict", json=bad)
        assert response.status_code == 422
