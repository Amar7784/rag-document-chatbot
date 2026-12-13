from fastapi.testclient import TestClient

from app.main import create_app


def client(settings):
    return TestClient(create_app(settings))


def test_health_and_documents(settings):
    with client(settings) as c:
        health = c.get("/api/health").json()
        assert health["status"] == "ok" and health["documents"] == 5
        names = [d["name"] for d in c.get("/api/documents").json()]
        assert "refund-and-cancellation-policy.md" in names


def test_ask_endpoint(settings):
    with client(settings) as c:
        r = c.post("/api/ask", json={"question": "How long is the free trial?"})
        assert r.status_code == 200
        body = r.json()
        assert "14-day" in body["answer"] and body["sources"]

        off_topic = c.post("/api/ask", json={"question": "What is the capital of France?"}).json()
        assert off_topic["refused"] is True


def test_ask_validates_input(settings):
    with client(settings) as c:
        assert c.post("/api/ask", json={"question": ""}).status_code == 422


def test_upload_then_ask(settings):
    with client(settings) as c:
        doc = b"# Office\n\nThe Acme office dog is a corgi named Biscuit who visits on Fridays."
        r = c.post("/api/documents", files={"file": ("office.md", doc, "text/markdown")})
        assert r.status_code == 200 and r.json()["documents"] == 6
        body = c.post("/api/ask", json={"question": "What is the name of the office dog?"}).json()
        assert "Biscuit" in body["answer"]
        assert body["sources"][0]["document"] == "office.md"


def test_upload_rejects_unsupported_types(settings):
    with client(settings) as c:
        r = c.post("/api/documents", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
        assert r.status_code == 400


def test_chat_page_is_served(settings):
    with client(settings) as c:
        assert "DocChat" in c.get("/").text
