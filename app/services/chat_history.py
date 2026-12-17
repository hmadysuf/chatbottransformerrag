"""Persistent local storage for chat sessions."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


class ChatHistoryStorageService:
    """Stores complete chat sessions in an atomic JSON file."""

    def __init__(self, history_file: Path) -> None:
        self.history_file = history_file
        self._lock = threading.Lock()
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    def _read_sessions(self) -> dict[str, list[dict[str, Any]]]:
        if not self.history_file.exists():
            return {}
        try:
            data = json.loads(self.history_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Gagal membaca riwayat chat: {self.history_file}") from exc
        if not isinstance(data, dict) or any(
            not isinstance(client_sessions, list)
            or any(not isinstance(session, dict) for session in client_sessions)
            for client_sessions in data.values()
        ):
            raise RuntimeError(f"Format riwayat chat tidak valid: {self.history_file}")
        return data

    def _write_sessions(self, sessions: dict[str, list[dict[str, Any]]]) -> None:
        temp_path = self.history_file.with_suffix(".tmp")
        temp_path.write_text(json.dumps(sessions, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp_path, self.history_file)

    def list_sessions(self, client_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_sessions().get(client_id, [])

    def save_session(self, client_id: str, session: dict[str, Any]) -> None:
        with self._lock:
            sessions = self._read_sessions()
            client_sessions = sessions.get(client_id, [])
            client_sessions = [item for item in client_sessions if item.get("id") != session["id"]]
            client_sessions.insert(0, session)
            sessions[client_id] = client_sessions
            self._write_sessions(sessions)

    def delete_session(self, client_id: str, session_id: str) -> bool:
        with self._lock:
            sessions = self._read_sessions()
            client_sessions = sessions.get(client_id, [])
            remaining = [item for item in client_sessions if item.get("id") != session_id]
            if len(remaining) == len(client_sessions):
                return False
            if remaining:
                sessions[client_id] = remaining
            else:
                sessions.pop(client_id, None)
            self._write_sessions(sessions)
            return True
