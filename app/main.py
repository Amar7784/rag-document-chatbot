"""FastAPI app: JSON API + a minimal chat page."""
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import SUPPORTED_EXTENSIONS
from .config import Settings, get_settings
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


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or RAGPipeline(settings)
        app.state.index_stats = app.state.pipeline.load_or_ingest()
        yield

    app = FastAPI(title="RAG Demo", version="1.0.0",
                  description="Ask questions over your documents, with cited answers.", lifespan=lifespan)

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
        }

    @app.get("/api/documents")
    def documents():
        return app.state.pipeline.documents()

    @app.post("/api/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        try:
            result = app.state.pipeline.ask(req.question.strip(), req.top_k)
        except Exception as exc:  # provider errors (bad key, network) -> clean 502
            raise HTTPException(status_code=502, detail=f"Answer generation failed: {type(exc).__name__}") from exc
        return asdict(result)

    @app.post("/api/ingest")
    def reingest():
        return app.state.pipeline.ingest()

    @app.post("/api/documents")
    async def upload(file: UploadFile):
        if not settings.allow_uploads:
            raise HTTPException(403, "Uploads are disabled (ALLOW_UPLOADS=false).")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename or "").name)
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS or name.startswith("."):
            raise HTTPException(400, f"Supported file types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        data = await file.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        settings.docs_dir.mkdir(parents=True, exist_ok=True)
        (settings.docs_dir / name).write_bytes(data)
        stats = app.state.pipeline.ingest()
        return {"uploaded": name, **stats}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
