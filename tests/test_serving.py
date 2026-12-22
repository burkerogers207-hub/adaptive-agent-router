import pytest
from fastapi.testclient import TestClient

from adaptive_agent_router.serving.app import create_app
from adaptive_agent_router.store import SQLiteStore
from adaptive_agent_router.system import AdaptiveAgentSystem


@pytest.fixture()
def client(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")
    app = create_app(system=AdaptiveAgentSystem(seed=9), store=store)
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_query_feedback_metrics_flow(client):
    r = client.post("/query", json={"query": "What does the knowledge base say about Vitamin D?"})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] and body["answer"] and body["trace"]["spans"]

    fb = client.post("/feedback", json={"request_id": body["request_id"], "reward": 0.8})
    assert fb.status_code == 200 and fb.json()["status"] == "updated"

    metrics = client.get("/metrics").json()
    assert metrics["total_requests"] == 1
    assert metrics["store"]["feedback_events"] == 1


def test_feedback_unknown_request_404(client):
    r = client.post("/feedback", json={"request_id": "nope", "reward": 0.5})
    assert r.status_code == 404


def test_query_validation(client):
    assert client.post("/query", json={"query": ""}).status_code == 422
    assert client.post("/feedback", json={"request_id": "x", "reward": 99}).status_code == 422
