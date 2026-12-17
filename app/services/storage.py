"""Document file storage & metadata registry (local disk + optional Supabase Storage)."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from app.core.config import Settings
from app.models.schemas import DocumentInfo


class DocumentStorageService:
    """Manages original uploaded document files and persistent metadata registry."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.upload_dir: Path = settings.upload_path
        self.metadata_file: Path = settings.metadata_path
        self._lock = threading.Lock()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.metadata_file.exists():
            self._write_metadata({})

    def _read_metadata(self) -> dict[str, dict]:
        if not self.metadata_file.exists():
            return {}
        try:
            data = json.loads(self.metadata_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _write_metadata(self, data: dict[str, dict]) -> None:
        tmp_path = self.metadata_file.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.metadata_file)

    @staticmethod
    def format_size(num_bytes: int) -> str:
        if num_bytes < 1024:
            return f"{num_bytes} B"
        if num_bytes < 1024 * 1024:
            return f"{num_bytes / 1024:.1f} KB"
        return f"{num_bytes / (1024 * 1024):.2f} MB"

    def save_file(self, doc_id: str, filename: str, content: bytes) -> tuple[Path, str, Optional[str]]:
        """Save file locally and optionally replicate to Supabase Storage bucket."""
        safe_name = Path(filename).name.replace("..", "_")
        local_path = self.upload_dir / f"{doc_id}_{safe_name}"
        local_path.write_bytes(content)

        storage_backend = "local"
        storage_url: Optional[str] = f"/api/documents/{doc_id}/download"

        if self.settings.supabase_url and self.settings.supabase_key:
            uploaded_url = self._upload_to_supabase(doc_id, safe_name, content)
            if uploaded_url:
                storage_backend = "supabase+local"
                storage_url = uploaded_url

        return local_path, storage_backend, storage_url

    def _upload_to_supabase(self, doc_id: str, safe_name: str, content: bytes) -> Optional[str]:
        """Optional upload to Supabase Storage REST API without extra heavy dependencies."""
        base_url = self.settings.supabase_url.rstrip("/")
        bucket = self.settings.supabase_bucket
        object_path = f"{doc_id}/{safe_name}"
        url = f"{base_url}/storage/v1/object/{bucket}/{object_path}"
        req = urllib.request.Request(
            url,
            data=content,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.settings.supabase_key}",
                "apikey": self.settings.supabase_key,
                "Content-Type": "application/octet-stream",
                "x-upsert": "true",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if 200 <= resp.status < 300:
                    return f"{base_url}/storage/v1/object/public/{bucket}/{object_path}"
        except (urllib.error.URLError, TimeoutError, OSError):
            return None
        return None

    def get_file_path(self, doc_id: str) -> Optional[Path]:
        for path in self.upload_dir.glob(f"{doc_id}_*"):
            if path.is_file():
                return path
        return None

    def register_document(self, doc: DocumentInfo) -> None:
        with self._lock:
            data = self._read_metadata()
            data[doc.id] = doc.model_dump()
            self._write_metadata(data)

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            data = self._read_metadata()
            docs = [DocumentInfo(**item) for item in data.values()]
            docs.sort(key=lambda d: d.uploaded_at, reverse=True)
            return docs

    def get_document(self, doc_id: str) -> Optional[DocumentInfo]:
        with self._lock:
            data = self._read_metadata()
            raw = data.get(doc_id)
            return DocumentInfo(**raw) if raw else None

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            data = self._read_metadata()
            existed = doc_id in data
            if existed:
                del data[doc_id]
                self._write_metadata(data)

        file_path = self.get_file_path(doc_id)
        if file_path and file_path.exists():
            file_path.unlink(missing_ok=True)
            existed = True

        return existed
