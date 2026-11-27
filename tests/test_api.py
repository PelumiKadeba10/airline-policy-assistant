import pytest
from fastapi.testclient import TestClient

from app.main import app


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


def test_ask_accepts_valid_input(client):
    r = client.post("/ask", json={"question": "  What is the baggage allowance?  "})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"answer", "sources"}
    # TODO: once rag.generate_answer is implemented, mock it and assert on real content
