"""API tests: happy path, validation, model-unavailable and inference errors."""

from __future__ import annotations

import pytest

VALID_EMAIL = {
    "subject": "Claim your reward now!!!",
    "body": "Click http://bit.ly/3xYz9 to claim your limited offer reward of $5000",
}


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"]["loaded"] is True


def test_analyze_valid_request(client, clean_history):
    response = client.post("/api/analyze", json=VALID_EMAIL)
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"analysis_id", "prediction", "explanation", "url_analysis", "risk", "model"}
    assert body["prediction"]["classification"] in {"Spam", "Legitimate", "Needs Review"}
    assert body["url_analysis"]["summary"]["url_count"] == 1
    assert body["risk"]["risk_band"] in {"Low", "Elevated", "High", "Critical"}
    assert body["limitations"]


def test_analyze_invalid_request(client):
    response = client.post("/api/analyze", json={"subject": "", "body": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_request"
    assert "subject" in body["error"]["message"].lower() or "body" in body["error"]["message"].lower()


def test_analyze_rejects_oversized_body(client):
    response = client.post("/api/analyze", json={"subject": "x", "body": "y" * 60_000})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_analyze_rejects_unknown_fields(client):
    response = client.post("/api/analyze", json={"subject": "x", "body": "y", "evil": 1})
    assert response.status_code == 422


def test_urls_endpoint(client):
    response = client.post(
        "/api/analyze/urls",
        json={"body": "see http://192.168.1.1/x and www.paypa1-secure.com/login"},
    )
    assert response.status_code == 200
    summary = response.json()["url_analysis"]["summary"]
    assert summary["url_count"] == 2


def test_mutations_catalog(client):
    response = client.get("/api/mutations/catalog")
    assert response.status_code == 200
    body = response.json()
    assert [group["key"] for group in body["groups"]] == ["formatting", "text_variation"]
    keys = {item["key"] for item in body["mutations"]}
    assert {"uppercase", "html_formatting", "character_substitution", "word_splitting"} <= keys
    for item in body["mutations"]:
        assert item["group"] in {"formatting", "text_variation"}
        assert item["tests"] and item["description"]


def test_mutations_run(client):
    response = client.post(
        "/api/mutations/run",
        json={"subject": "Claim your reward", "body": "Click here now", "mutations": ["uppercase"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["mutations_tested"] == 1
    assert body["results"][0]["mutation"]["key"] == "uppercase"
    row = body["results"][0]
    assert row["preview"]
    assert row["absolute_probability_change"] == pytest.approx(abs(row["score_delta"]), abs=1e-6)
    assert row["group"] == "formatting"
    consistency = body["summary"]["prediction_consistency"]
    assert consistency["ratio"] == f"{consistency['stable']}/{consistency['tested']}"
    assert len(body["summary"]["by_group"]) == 2


def test_mutations_reject_unknown_key(client):
    response = client.post(
        "/api/mutations/run",
        json={"subject": "a", "body": "b", "mutations": ["teleport"]},
    )
    assert response.status_code == 422
    assert "Unknown mutation" in response.json()["error"]["message"]


def test_model_metrics_are_real(client):
    response = client.get("/api/model/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["metrics"]["test_metrics"]["f1"] > 0


def test_model_info(client):
    response = client.get("/api/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["status"]["loaded"] is True
    assert body["reputation"]["status"] == "disabled"


def test_history_flow(client, clean_history):
    created = client.post("/api/analyze", json=VALID_EMAIL).json()
    analysis_id = created["analysis_id"]

    listing = client.get("/api/history").json()
    assert listing["total"] >= 1
    assert any(item["analysis_id"] == analysis_id for item in listing["items"])

    stats = client.get("/api/history/stats").json()
    assert stats["total"] >= 1

    detail = client.get(f"/api/history/{analysis_id}")
    assert detail.status_code == 200
    assert detail.json()["analysis_id"] == analysis_id
    # content is stored locally and returned by the detail view
    assert detail.json()["subject"] == VALID_EMAIL["subject"]
    assert detail.json()["body"] == VALID_EMAIL["body"]

    deleted = client.delete(f"/api/history/{analysis_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    missing = client.delete(f"/api/history/{analysis_id}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_history_can_be_cleared(client, clean_history):
    client.post("/api/analyze", json=VALID_EMAIL)
    response = client.delete("/api/history")
    assert response.status_code == 200
    assert client.get("/api/history").json()["total"] == 0


def test_model_unavailable_returns_503(client, monkeypatch):
    from app.api import deps
    from app.ml.model_loader import ModelRegistry

    empty = ModelRegistry("/tmp/mailsentry-no-such-artifact-dir")
    monkeypatch.setattr(deps, "registry", empty)
    response = client.post("/api/analyze", json=VALID_EMAIL)
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "model_unavailable"
    assert "train" in body["error"]["hint"].lower()


def test_unexpected_inference_error_returns_clean_500(client, monkeypatch):
    from app.ml.model_loader import registry

    def explode(*args, **kwargs):
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(registry.load(), "score_batch", explode)
    response = client.post("/api/analyze", json=VALID_EMAIL)
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    # no stack trace or internal detail leaks to the client
    assert "simulated inference failure" not in body["error"]["message"]
    assert "Traceback" not in response.text


def test_index_and_static_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "MailSentry" in page.text
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


# --------------------------------------------------------------------------- #
# Scan history: stored content, read-only detail, persistence
# --------------------------------------------------------------------------- #
SCAN = {
    "subject": "Quarterly numbers for review",
    "body": "Hi team,\n\nAttached are the Q3 figures.\n\nThanks,\nArun",
}


def test_scan_detail_returns_stored_subject_and_body(client, clean_history):
    created = client.post("/api/analyze", json=SCAN).json()
    detail = client.get(f"/api/history/{created['analysis_id']}").json()

    assert detail["subject"] == SCAN["subject"]
    assert detail["body"] == SCAN["body"]
    assert detail["has_content"] is True
    # everything else on the record is preserved unchanged
    assert detail["classification"] == created["prediction"]["classification"]
    assert detail["spam_score"] == pytest.approx(created["prediction"]["spam_score"], abs=1e-4)
    assert detail["risk_band"] == created["risk"]["risk_band"]
    assert detail["risk_score"] == pytest.approx(created["risk"]["risk_score"], abs=0.05)
    assert detail["model_version"] == created["model"]["version"]
    assert detail["created_at"]


def test_scan_list_omits_the_body(client, clean_history):
    client.post("/api/analyze", json=SCAN)
    listing = client.get("/api/history").json()
    item = listing["items"][0]
    assert "body" not in item and "subject" not in item
    assert item["has_content"] is True
    assert listing["content_policy"]
    assert "locally" in listing["content_policy"]


def test_opening_a_scan_does_not_create_a_record(client, clean_history):
    created = client.post("/api/analyze", json=SCAN).json()
    before = client.get("/api/history").json()["total"]
    client.get(f"/api/history/{created['analysis_id']}")
    client.get(f"/api/history/{created['analysis_id']}")
    after = client.get("/api/history").json()["total"]
    assert before == after == 1


def test_reanalysing_creates_a_new_scan(client, clean_history):
    first = client.post("/api/analyze", json=SCAN).json()
    second = client.post("/api/analyze", json=SCAN).json()

    assert first["analysis_id"] != second["analysis_id"]
    assert client.get("/api/history").json()["total"] == 2
    for created in (first, second):
        detail = client.get(f"/api/history/{created['analysis_id']}").json()
        assert detail["body"] == SCAN["body"]


def test_deleting_a_scan_removes_its_stored_content(client, clean_history):
    import sqlite3

    from app.config import settings

    created = client.post("/api/analyze", json=SCAN).json()
    analysis_id = created["analysis_id"]

    assert client.delete(f"/api/history/{analysis_id}").status_code == 200
    assert client.get(f"/api/history/{analysis_id}").status_code == 404

    conn = sqlite3.connect(settings.database_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM analyses WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == 0, "the stored subject and body must be gone with the row"


def test_delete_all_removes_stored_content(client, clean_history):
    import sqlite3

    from app.config import settings

    client.post("/api/analyze", json=SCAN)
    assert client.delete("/api/history").status_code == 200
    assert client.get("/api/history").json()["total"] == 0

    conn = sqlite3.connect(settings.database_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_history_content_persists_across_a_reconnect(client, clean_history):
    from app.config import settings
    from app.storage.database import Database

    created = client.post("/api/analyze", json=SCAN).json()
    # drop the cached connection, the way a restart would
    Database(settings.database_path).close()

    detail = client.get(f"/api/history/{created['analysis_id']}").json()
    assert detail["body"] == SCAN["body"]
    assert detail["subject"] == SCAN["subject"]


def test_stored_content_is_the_original_not_a_mutation(client, clean_history):
    client.post("/api/mutations/run", json={**SCAN, "mutations": ["uppercase", "character_substitution"]})
    created = client.post("/api/analyze", json=SCAN).json()
    detail = client.get(f"/api/history/{created['analysis_id']}").json()

    assert detail["body"] == SCAN["body"]
    assert detail["body"] != SCAN["body"].upper()


def test_content_storage_can_be_switched_off(monkeypatch):
    from types import SimpleNamespace

    from app.services import history_service

    stub = SimpleNamespace(store_email_content=False, max_subject_chars=500, max_body_chars=50_000)
    monkeypatch.setattr(history_service, "settings", stub)
    assert history_service._stored_content("subject", "body") == ("", "")


def test_legacy_rows_without_content_columns_still_load(client, clean_history):
    """A row written before the subject/body columns existed must still render."""
    import sqlite3

    from app.config import settings

    conn = sqlite3.connect(settings.database_path)
    try:
        conn.execute(
            """INSERT INTO analyses
               (analysis_id, created_at, classification, spam_score, needs_review, risk_band,
                risk_score, url_count, subject_preview, model_version, latency_ms, subject, body)
               VALUES ('legacy0001', '2026-01-01T00:00:00+00:00', 'Spam', 0.9, 0, 'High',
                       70.0, 1, 'legacy preview', 'tf-idf-test', 1.0, NULL, NULL)"""
        )
        conn.commit()
    finally:
        conn.close()

    detail = client.get("/api/history/legacy0001")
    assert detail.status_code == 200
    assert detail.json()["subject"] == ""
    assert detail.json()["body"] == ""
    assert detail.json()["has_content"] is False
    assert detail.json()["content_stored"] == "subject preview only"


# --------------------------------------------------------------------------- #
# Notebook pages: dataset profile and the 11-model benchmark
# --------------------------------------------------------------------------- #
def test_dataset_eda_endpoint(client):
    response = client.get("/api/dataset/eda")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["class_balance"]["spam"] >= 1
    for feature in ("num_characters", "num_words"):
        spam_hist = body["length_features"][feature]["spam"]["histogram"]
        assert len(spam_hist["counts"]) == len(spam_hist["edges"]) - 1
    assert "target" in body["correlation"]["columns"]
    assert len(body["correlation"]["matrix"]) == len(body["correlation"]["columns"])
    assert body["top_tokens"]["spam"]


def test_model_comparison_endpoint(client):
    response = client.get("/api/models/comparison")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert len(body["models"]) >= 2
    assert any(row["deployed"] for row in body["models"])
    for row in body["models"]:
        assert 0.0 <= row["precision"] <= 1.0
        assert row["train_seconds"] >= 0


def test_analyze_reports_linear_explanation(client, clean_history):
    body = client.post("/api/analyze", json={
        "subject": "Verify your account",
        "body": "Your account will be suspended. Click here to claim your reward.",
    }).json()
    assert "linear feature contributions" in body["explanation"]["method"]
    assert body["prediction"]["probability_kind"] == "calibrated_probability"
    assert body["prediction"]["spam_threshold"] > 0


def test_history_search_filters_stored_text(client, clean_history):
    client.post("/api/analyze", json={"body": "WINNER!! claim your free prize reward now"})
    client.post("/api/analyze", json={"body": "ok lar, see you at the usual place tomorrow"})

    match = client.get("/api/history", params={"q": "prize"}).json()
    assert match["total"] == 1
    assert "prize" in match["items"][0]["subject_preview"].lower()

    none = client.get("/api/history", params={"q": "zzzznotfound"}).json()
    assert none["total"] == 0
    assert none["items"] == []
