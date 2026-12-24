"""API tests, focused on the part-3 deliverable: request bodies.

A tiny checkpoint is built in a temporary directory so the suite does not depend
on a training run. The 422 bodies are asserted by ``loc`` and ``type`` rather
than status code alone; a framework upgrade that changes the error shape should
fail loudly.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from attn_lab import data
from attn_lab.api import create_app
from attn_lab.model import CharTransformer
from attn_lab.train import TrainConfig, save_run

VALID = {
    "title": "Attention scores saturate",
    "description": "  Logits reach 30 before scaling.  ",
    "priority": "High",
    "owner": "ml-platform",
    "tags": ["attention"],
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    directory = tmp_path_factory.mktemp("api-models")
    vocab = data.Vocab.from_text("abcdefghij ")
    data.save_vocab(vocab, directory / "vocab.json")
    model = CharTransformer(vocab.size, d_model=16, n_heads=2, n_layers=1, block=16, seed=0)
    save_run(model, TrainConfig(epochs=1), directory / "tiny", extra={"val": {"bpc": 3.0}, "test": {"bpc": 3.1}})
    app = create_app(models_dir=directory, model_stem="tiny")
    with TestClient(app) as c:
        yield c


def test_health_does_not_need_the_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_model_info_reports_the_checkpoint(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["checkpoint"] == "tiny"
    assert body["d_model"] == 16
    assert body["params"] > 0
    assert body["vocab_size"] == 13


def test_generate_request_body_and_response_model(client):
    r = client.post("/generate", json={"prompt": "abc", "n_tokens": 8, "seed": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["text"].startswith("abc")
    assert set(body) == {"prompt", "text", "n_tokens", "temperature", "top_k", "seed"}


def test_generate_rejects_out_of_range_temperature(client):
    r = client.post("/generate", json={"prompt": "abc", "temperature": 3.0})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "temperature"]
    assert err["type"] == "less_than_equal"


def test_attention_matrix_shape_and_rows(client):
    r = client.post("/attention", json={"text": "abc", "layer": 0, "head": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["shape"] == [3, 3]
    weights = np.array(body["weights"])
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-9)
    # Causal: nothing above the diagonal.
    assert np.all(np.triu(weights, k=1) == 0.0)


def test_attention_head_out_of_range_is_404_not_422(client):
    r = client.post("/attention", json={"text": "abc", "layer": 0, "head": 5})
    assert r.status_code == 404
    assert "does not exist" in r.json()["detail"]


def test_create_ticket_returns_201_and_narrow_schema(client):
    r = client.post("/tickets", json=VALID)
    assert r.status_code == 201
    body = r.json()
    assert body["id"] > 0
    assert body["title"] == "Attention scores saturate"
    assert body["description"] == "Logits reach 30 before scaling."  # stripped
    assert body["priority"] == "High"
    assert body["status"] == "open"
    # The internal record has these; TicketOut must not.
    assert "reporter_email" not in body
    assert "internal_notes" not in body


def test_blank_description_is_422_with_a_body_loc(client):
    r = client.post("/tickets", json={**VALID, "description": "   "})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "description"]
    assert err["type"] == "value_error"
    assert "non-space" in err["msg"]


def test_blank_title_is_422_after_trimming(client):
    r = client.post("/tickets", json={**VALID, "title": "  a  "})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "title"]
    assert err["type"] == "value_error"


def test_priority_enum_is_case_sensitive(client):
    r = client.post("/tickets", json={**VALID, "priority": "high"})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "priority"]
    assert err["type"] == "enum"


def test_unknown_body_field_is_rejected(client):
    r = client.post("/tickets", json={**VALID, "internal_notes": "not yours"})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "internal_notes"]
    assert err["type"] == "extra_forbidden"


def test_missing_owner_is_422(client):
    payload = dict(VALID)
    payload.pop("owner")
    r = client.post("/tickets", json=payload)
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "missing"


def test_too_many_tags_is_422(client):
    r = client.post("/tickets", json={**VALID, "tags": ["a", "b", "c", "d", "e", "f"]})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "tags"]


def test_list_tickets_filters_by_priority(client):
    r = client.get("/tickets", params={"priority": "High", "limit": 2})
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) <= 2
    assert all(row["priority"] == "High" for row in rows)
    assert all("internal_notes" not in row for row in rows)


def test_patch_only_changes_sent_fields(client):
    created = client.post("/tickets", json=VALID).json()
    r = client.patch(f"/tickets/{created['id']}", json={"status": "done"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done"
    assert body["description"] == created["description"]
    assert body["priority"] == created["priority"]


def test_unknown_ticket_is_404(client):
    r = client.get("/tickets/999999")
    assert r.status_code == 404


def test_bad_path_type_is_422_int_parsing(client):
    r = client.get("/tickets/abc")
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["path", "ticket_id"]
    assert err["type"] == "int_parsing"
