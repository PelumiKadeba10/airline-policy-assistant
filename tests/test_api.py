import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import AskResponse, Source


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "body",
    [
        {},                                # missing question
        {"question": ""},                  # empty
        {"question": "  a  "},             # too short after stripping
        {"question": "x" * 501},           # too long
        {"question": 123},                 # wrong type
        {"question": "valid question", "extra": 1},  # unknown field
    ],
)
def test_ask_rejects_invalid_input(client, body):
    r = client.post("/ask", json=body)
    assert r.status_code == 422
    # Generic message only; no pydantic internals leaked.
    assert r.json() == {"detail": "Invalid request. 'question' must be 3-500 characters."}


def test_ask_accepts_valid_input(client, monkeypatch):
    seen = {}

    def fake_generate(question):
        seen["question"] = question
        return AskResponse(answer="2 bags.", sources=[Source(page=2, snippet="Two bags of 23kg")])

    monkeypatch.setattr("app.main.rag.generate_answer", fake_generate)
    r = client.post("/ask", json={"question": "  What is the baggage allowance?  "})
    assert r.status_code == 200
    assert r.json() == {"answer": "2 bags.", "sources": [{"page": 2, "snippet": "Two bags of 23kg"}]}
    assert seen["question"] == "What is the baggage allowance?"  # whitespace stripped


def test_ask_internal_error_is_generic(monkeypatch):
    def boom(question):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("app.main.rag.generate_answer", boom)
    r = TestClient(app, raise_server_exceptions=False).post("/ask", json={"question": "valid question"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Something went wrong. Please try again."}
    assert "secret" not in r.text


def test_ask_quota_exhausted_returns_friendly_503(monkeypatch):
    from app import rag

    def exhausted(question):
        raise rag.LLMQuotaExceeded

    monkeypatch.setattr("app.main.rag.generate_answer", exhausted)
    r = TestClient(app, raise_server_exceptions=False).post("/ask", json={"question": "valid question"})
    assert r.status_code == 503
    assert r.json() == {"detail": "The assistant has reached its usage limit for now. Please try again later."}
