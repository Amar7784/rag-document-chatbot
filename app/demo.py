"""Helpers for running DocChat as a public demo (DEMO_MODE=true).

In demo mode every visitor shares the read-only sample knowledge base. A file a visitor uploads
goes into a private workspace tied to their browser tab (an unguessable id sent in a header),
so nobody else can search it, and the workspace is deleted after a set time.
"""
from __future__ import annotations

import ipaddress
import secrets
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from starlette.requests import Request

from .config import Settings
from .rag import RAGPipeline

SESSION_HEADER = "X-DocChat-Session"


@dataclass
class Workspace:
    sid: str
    root: Path
    created: float
    uploads: list[str] = field(default_factory=list)
    pipeline: RAGPipeline | None = None
    owner: str = ""  # the visitor's address

    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"

    @property
    def index_dir(self) -> Path:
        return self.root / "index"


class SessionStore:
    """Private per-visitor workspaces with a fixed lifetime and a cap on how many exist."""

    def __init__(self, settings: Settings, ttl_seconds: int, max_sessions: int) -> None:
        self.settings = settings
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self.base = Path(tempfile.mkdtemp(prefix="docchat-sessions-"))
        self._items: dict[str, Workspace] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def _drop(self, sid: str) -> None:
        ws = self._items.pop(sid, None)
        if ws:
            shutil.rmtree(ws.root, ignore_errors=True)

    def purge_expired(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            for sid in [s for s, ws in self._items.items() if now - ws.created > self.ttl]:
                self._drop(sid)

    def get(self, sid: str | None) -> Workspace | None:
        if not sid:
            return None
        self.purge_expired()
        return self._items.get(sid)

    def _make_room(self, owner: str) -> None:
        """When full, drop the oldest session of whoever holds the most, so one visitor can't push the others out."""
        held = Counter(ws.owner for ws in self._items.values())
        held[owner] += 1
        while len(self._items) >= self.max_sessions:
            victim = min(self._items.values(), key=lambda w: (-held[w.owner], w.created))
            held[victim.owner] -= 1
            self._drop(victim.sid)

    def create(self, owner: str = "") -> Workspace:
        self.purge_expired()
        with self._lock:
            self._make_room(owner)
            sid = secrets.token_urlsafe(24)
            root = self.base / sid
            (root / "docs").mkdir(parents=True)
            shutil.copytree(self.settings.docs_dir, root / "docs", dirs_exist_ok=True)
            ws = Workspace(sid=sid, root=root, created=time.time(), owner=owner)
            self._items[sid] = ws
            return ws

    def expires_in(self, ws: Workspace) -> int:
        return max(0, int(ws.created + self.ttl - time.time()))

    def close(self) -> None:
        with self._lock:
            self._items.clear()
        shutil.rmtree(self.base, ignore_errors=True)


class RateLimiter:
    """Sliding-window limiter: at most `limit` events per `window` seconds for each key."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit = limit
        self.window = window
        self._events: dict[str, deque] = {}
        self._next_sweep = 0.0
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            if now >= self._next_sweep:  # forget visitors who have gone quiet, so memory stays bounded
                self._events = {k: v for k, v in self._events.items() if v and now - v[-1] < self.window}
                self._next_sweep = now + self.window
            q = self._events.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def client_ip(request: Request, settings: Settings) -> str:
    """The visitor's address for the per-visitor limits, only from places a visitor can't write to.

    Anyone can send X-Forwarded-For, and proxies add to the end of it, so its first entry proves nothing."""
    peer = request.client.host if request.client else ""
    header = settings.client_ip_header or ("cf-connecting-ip" if settings.render else "")
    candidates = [request.headers.get(header, "").split(",")[-1]] if header else []
    if settings.render and not settings.client_ip_header:
        # Only if Render stops passing Cloudflare's header on: every visitor would otherwise share one limit.
        # This one can be faked, so the demo's overall limits are what still hold.
        candidates.append(request.headers.get("x-forwarded-for", "").split(",")[0])
    for value in [*candidates, peer]:
        try:
            ip = ipaddress.ip_address(value.strip())
        except ValueError:
            continue
        if ip.version == 6:  # one connection usually gets a whole /64, so count it as one visitor
            return str(ip.ipv4_mapped or ipaddress.ip_network((ip, 64), strict=False))
        return str(ip)
    return peer or "unknown"
