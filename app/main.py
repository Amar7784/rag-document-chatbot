"""FastAPI app: JSON API + a minimal chat page."""
from __future__ import annotations

import re
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import check_auth, from_another_site
from .chunking import SUPPORTED_EXTENSIONS
from .config import Settings, get_settings
from .demo import SESSION_HEADER, RateLimiter, SessionStore, Workspace
from .rag import RAGPipeline

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)


class SourceOut(BaseModel):
    n: int
    document: str
    section: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceOut]
    top_score: float
    latency_ms: int


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()
    check_auth(settings)
    demo = settings.demo_mode

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or RAGPipeline(settings)
        app.state.index_stats = app.state.pipeline.load_or_ingest()
        app.state.base_docs = {d["name"] for d in app.state.pipeline.documents()}
        app.state.sessions = None
        if demo:
            app.state.sessions = SessionStore(settings, settings.demo_session_minutes * 60, settings.demo_max_sessions)
        yield
        if app.state.sessions:
            app.state.sessions.close()

    app = FastAPI(title="RAG Demo", version="1.1.0",
                  description="Ask questions over your documents, with cited answers.", lifespan=lifespan)

    @app.middleware("http")
    async def refuse_other_sites(request: Request, call_next):
        if from_another_site(request):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, status_code=403)
        return await call_next(request)

    def auth(request: Request) -> None:
        if settings.api_token:
            given = request.headers.get("authorization", "").encode()
            if not secrets.compare_digest(given, f"Bearer {settings.api_token}".encode()):
                raise HTTPException(401, "Missing or wrong API token.")

    api = [Depends(auth)]

    ask_limit = RateLimiter(settings.demo_asks_per_minute, 60)
    ask_limit_all = RateLimiter(settings.demo_asks_per_minute * 15, 60)
    upload_limit = RateLimiter(settings.demo_uploads_per_hour, 3600)

    def workspace(request: Request) -> Workspace | None:
        if not demo:
            return None
        return app.state.sessions.get(request.headers.get(SESSION_HEADER))

    def pipeline_for(request: Request) -> RAGPipeline:
        ws = workspace(request)
        return ws.pipeline if ws and ws.pipeline else app.state.pipeline

    @app.get("/api/health")
    def health():
        p: RAGPipeline = app.state.pipeline
        return {
            "status": "ok",
            "llm_provider": settings.llm_provider,
            "embedding_provider": settings.embedding_provider,
            "documents": len(p.documents()),
            "chunks": p.store.size,
            "similarity_threshold": settings.threshold,
            "allow_uploads": settings.allow_uploads,
            "max_upload_mb": settings.max_upload_mb,
            "auth": bool(settings.api_token),
            "demo_mode": demo,
            "demo_session_minutes": settings.demo_session_minutes if demo else None,
            "demo_max_uploads": settings.demo_max_uploads if demo else None,
            "project_url": settings.project_url,
            "author_name": settings.author_name,
            "author_url": settings.author_url,
        }

    @app.get("/api/documents", dependencies=api)
    def documents(request: Request):
        ws = workspace(request)
        docs = pipeline_for(request).documents()
        if ws:
            for d in docs:
                d["private"] = d["name"] in ws.uploads
        return docs

    @app.post("/api/ask", response_model=AskResponse, dependencies=api)
    def ask(req: AskRequest, request: Request):
        if demo and not (ask_limit.allow(client_ip(request)) and ask_limit_all.allow("*")):
            raise HTTPException(429, "Too many questions in a short time. Please wait a minute and try again.")
        try:
            result = pipeline_for(request).ask(req.question.strip(), req.top_k)
        except Exception as exc:  # provider errors (bad key, network) -> clean 502
            raise HTTPException(status_code=502, detail=f"Answer generation failed: {type(exc).__name__}") from exc
        return asdict(result)

    @app.post("/api/ingest", dependencies=api)
    def reingest():
        if demo:
            raise HTTPException(403, "Re-indexing is turned off in the public demo.")
        return app.state.pipeline.ingest()

    async def read_upload(file: UploadFile) -> tuple[str, bytes]:
        name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename or "").name)
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS or name.startswith("."):
            raise HTTPException(400, f"Supported file types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        if not data.strip():
            raise HTTPException(400, "The file is empty.")
        if name.lower().endswith(".pdf"):
            check_pdf(data)
        return name, data

    def check_pdf(data: bytes) -> None:
        import io

        from pypdf import PdfReader

        try:
            pages = len(PdfReader(io.BytesIO(data)).pages)
        except Exception as exc:
            raise HTTPException(400, "Could not read that PDF.") from exc
        if pages > settings.max_pdf_pages:
            raise HTTPException(413, f"PDFs are limited to {settings.max_pdf_pages} pages.")

    def index_into(target: RAGPipeline, path: Path) -> dict:
        try:
            return target.ingest()
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(400, "Could not index that file. Is it a readable text, markdown or PDF file?") from exc

    @app.post("/api/documents", dependencies=api)
    async def upload(file: UploadFile, request: Request):
        if not settings.allow_uploads:
            raise HTTPException(403, "Uploads are disabled (ALLOW_UPLOADS=false).")
        if demo:
            return await upload_private(file, request)
        name, data = await read_upload(file)
        settings.docs_dir.mkdir(parents=True, exist_ok=True)
        path = settings.docs_dir / name
        path.write_bytes(data)
        stats = await run_in_threadpool(index_into, app.state.pipeline, path)
        return {"uploaded": name, **stats}

    async def upload_private(file: UploadFile, request: Request) -> dict:
        if not upload_limit.allow(client_ip(request)):
            raise HTTPException(429, "Upload limit reached for now. Please try again later.")
        name, data = await read_upload(file)
        sessions: SessionStore = app.state.sessions
        ws = sessions.get(request.headers.get(SESSION_HEADER)) or sessions.create()
        if len(ws.uploads) >= settings.demo_max_uploads:
            raise HTTPException(409, f"The demo keeps up to {settings.demo_max_uploads} of your files at a time.")
        if name in app.state.base_docs or name in ws.uploads:
            name = f"my-{len(ws.uploads) + 1}-{name}"
        path = ws.docs_dir / name
        path.write_bytes(data)
        if ws.pipeline is None:
            own = settings.model_copy(update={"docs_dir": ws.docs_dir, "index_dir": ws.index_dir})
            shared = app.state.pipeline
            # TF-IDF is fitted to each corpus, so it can't be shared. Model-based embedders can.
            embedder = None if settings.embedding_provider == "tfidf" else shared.embedder
            ws.pipeline = RAGPipeline(own, embedder=embedder, generator=shared.generator)
        try:
            stats = await run_in_threadpool(index_into, ws.pipeline, path)
        except HTTPException:
            if not ws.uploads:
                ws.pipeline = None  # nothing of theirs indexed yet: fall back to the shared index
            raise
        ws.uploads.append(name)
        return {"uploaded": name, **stats, "session": ws.sid, "private": True,
                "expires_in_seconds": sessions.expires_in(ws)}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
