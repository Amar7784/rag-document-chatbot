"""Public demo mode: shared read-only samples, private per-visitor uploads, limits."""
import time

from fastapi.testclient import TestClient

from app.demo import RateLimiter, SessionStore
from app.main import create_app

DOG = b"# Office\n\nThe Acme office dog is a corgi named Biscuit who visits on Fridays."
HEADER = "X-DocChat-Session"


def demo_client(settings, **overrides):
    return TestClient(create_app(settings.model_copy(update={"demo_mode": True, **overrides})))


def upload(c, name="office.md", data=DOG, sid=None):
    headers = {HEADER: sid} if sid else {}
    return c.post("/api/documents", files={"file": (name, data, "text/markdown")}, headers=headers)


def test_upload_is_private_to_the_session(settings):
    with demo_client(settings) as c:
        r = upload(c)
        assert r.status_code == 200
        body = r.json()
        sid = body["session"]
        assert body["private"] is True and body["documents"] == 6 and body["expires_in_seconds"] > 0

        mine = c.post("/api/ask", json={"question": "What is the name of the office dog?"}, headers={HEADER: sid}).json()
        assert "Biscuit" in mine["answer"]

        # Another visitor (no session id, or a made-up one) can't see or search it.
        for headers in ({}, {HEADER: "not-a-real-session"}):
            other = c.post("/api/ask", json={"question": "What is the name of the office dog?"}, headers=headers).json()
            assert "Biscuit" not in other["answer"]
            names = [d["name"] for d in c.get("/api/documents", headers=headers).json()]
            assert "office.md" not in names and len(names) == 5

        docs = {d["name"]: d for d in c.get("/api/documents", headers={HEADER: sid}).json()}
        assert docs["office.md"]["private"] is True
        assert docs["pricing-and-plans.md"]["private"] is False


def test_shared_sample_docs_are_untouched(settings):
    with demo_client(settings) as c:
        upload(c)
        assert sorted(p.name for p in settings.docs_dir.iterdir()) == [
            "api-rate-limits.md", "getting-started.md", "pricing-and-plans.md",
            "refund-and-cancellation-policy.md", "security-and-data-privacy.md"]
        assert c.post("/api/ingest").status_code == 403


def test_upload_limit_per_session(settings):
    with demo_client(settings, demo_max_uploads=2) as c:
        sid = upload(c, "a.md").json()["session"]
        assert upload(c, "b.md", sid=sid).status_code == 200
        r = upload(c, "c.md", sid=sid)
        assert r.status_code == 409


def test_same_name_as_a_sample_doc_does_not_replace_it(settings):
    with demo_client(settings) as c:
        r = upload(c, "pricing-and-plans.md", b"# Pricing\n\nEverything is free forever.")
        assert r.json()["uploaded"].startswith("my-")
        assert len(c.get("/api/documents", headers={HEADER: r.json()["session"]}).json()) == 6


def test_ask_rate_limit(settings):
    with demo_client(settings, demo_asks_per_minute=2) as c:
        for _ in range(2):
            assert c.post("/api/ask", json={"question": "How long is the free trial?"}).status_code == 200
        assert c.post("/api/ask", json={"question": "How long is the free trial?"}).status_code == 429
        # A different visitor still gets through.
        ok = c.post("/api/ask", json={"question": "How long is the free trial?"}, headers={"X-Forwarded-For": "203.0.113.9"})
        assert ok.status_code == 200


def test_bad_pdf_is_rejected_cleanly(settings):
    with demo_client(settings) as c:
        r = c.post("/api/documents", files={"file": ("broken.pdf", b"%PDF-1.4 not really", "application/pdf")})
        assert r.status_code == 400


def test_health_reports_demo_settings(settings):
    with demo_client(settings, project_url="https://example.com/repo", author_name="A. Dev") as c:
        h = c.get("/api/health").json()
        assert h["demo_mode"] is True and h["demo_max_uploads"] == 3 and h["author_name"] == "A. Dev"


def test_sessions_expire_and_are_capped(settings):
    store = SessionStore(settings, ttl_seconds=60, max_sessions=2)
    try:
        a, b = store.create(), store.create()
        c = store.create()  # evicts the oldest
        assert store.get(a.sid) is None and store.get(c.sid) is not None and len(store) == 2
        assert not a.root.exists()
        store.purge_expired(now=time.time() + 120)
        assert len(store) == 0 and not b.root.exists()
    finally:
        store.close()


def test_rate_limiter_window():
    rl = RateLimiter(2, 10)
    assert rl.allow("x", 0) and rl.allow("x", 1) and not rl.allow("x", 2)
    assert rl.allow("x", 11)
