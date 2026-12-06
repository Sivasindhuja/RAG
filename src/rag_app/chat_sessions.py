from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ChatTurn:
    role: str
    content: str
    created_at: float
    request_id: str | None = None


@dataclass
class ChatSession:
    session_id: str
    created_at: float
    updated_at: float
    turns: List[ChatTurn] = field(default_factory=list)


class ChatSessionStore:
    def __init__(self, ttl_seconds: int = 3600, max_turns: int = 20):
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns
        self._sessions: Dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def _cleanup_locked(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s.updated_at > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_or_create(self, session_id: str | None) -> ChatSession:
        now = time.time()
        with self._lock:
            self._cleanup_locked()
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or str(uuid.uuid4())
            session = ChatSession(session_id=sid, created_at=now, updated_at=now, turns=[])
            self._sessions[sid] = session
            return session

    def append_turn(self, session_id: str, role: str, content: str, request_id: str | None = None) -> ChatSession:
        now = time.time()
        with self._lock:
            self._cleanup_locked()
            session = self._sessions.get(session_id)
            if not session:
                session = ChatSession(session_id=session_id, created_at=now, updated_at=now, turns=[])
                self._sessions[session_id] = session
            session.turns.append(ChatTurn(role=role, content=content, created_at=now, request_id=request_id))
            # keep last N turns only (session-only memory)
            if len(session.turns) > self.max_turns:
                session.turns = session.turns[-self.max_turns :]
            session.updated_at = now
            return session

    def get(self, session_id: str) -> ChatSession | None:
        with self._lock:
            self._cleanup_locked()
            return self._sessions.get(session_id)
