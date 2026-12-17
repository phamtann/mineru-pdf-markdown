"""Thread-safe JSONL checkpoint store for chunked LLM operations.

Keys are computed as `sha1(salt + "\\0" + chunk)` where `salt` encodes
`op|provider|model|target_lang|glossary_hash|prompt_v` so switching model,
language, glossary, or prompt version never reuses stale cached chunks.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def build_salt(
    *,
    op: str,
    provider: str = "",
    model: str = "",
    target_lang: str = "",
    glossary_hash: str = "",
    prompt_v: str = "",
    extra_hash: str = "",
) -> str:
    """Build canonical checkpoint salt encoding full execution context."""
    parts = [
        op.strip(),
        provider.strip(),
        model.strip(),
        target_lang.strip(),
        glossary_hash.strip(),
        prompt_v.strip(),
    ]
    if extra_hash.strip():
        parts.append(extra_hash.strip())
    return "|".join(parts)


def compute_chunk_key(salt: str, chunk: str) -> str:
    """Return hex SHA-1 digest of `salt + '\\0' + chunk`."""
    payload = f"{salt}\x00{chunk}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


class CheckpointStore:
    """Thread-safe JSONL checkpoint store with resilient partial-line recovery."""

    def __init__(
        self,
        path: Optional[Union[Path, str]] = None,
        *,
        salt: str = "",
        auto_load: bool = True,
    ) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.salt = salt
        self._lock = threading.Lock()
        self._entries: Dict[str, str] = {}
        self._skipped_corrupt_lines = 0
        self._needs_newline_repair = False
        if auto_load and self.path is not None:
            self.load()

    @property
    def skipped_corrupt_lines(self) -> int:
        """Number of malformed/partial JSONL lines skipped during load."""
        with self._lock:
            return self._skipped_corrupt_lines

    def key_for(self, chunk: str) -> str:
        """Compute the cache key for `chunk` under this store's salt."""
        return compute_chunk_key(self.salt, chunk)

    def load(self) -> int:
        """Load valid JSONL entries from disk, skipping partial or corrupted lines."""
        with self._lock:
            self._entries.clear()
            self._skipped_corrupt_lines = 0
            if self.path is None or not self.path.exists():
                return 0
            try:
                raw_text = self.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return 0

            for line in raw_text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except ValueError:
                    self._skipped_corrupt_lines += 1
                    continue
                if not isinstance(obj, dict):
                    self._skipped_corrupt_lines += 1
                    continue
                h = obj.get("hash")
                res = obj.get("result")
                if isinstance(h, str) and h and isinstance(res, str):
                    self._entries[h] = res
                else:
                    self._skipped_corrupt_lines += 1
            if raw_text and not raw_text.endswith("\n"):
                self._needs_newline_repair = True
                try:
                    with open(self.path, "a", encoding="utf-8") as fh:
                        fh.write("\n")
                        fh.flush()
                        try:
                            os.fsync(fh.fileno())
                        except OSError:
                            pass
                    self._needs_newline_repair = False
                except OSError:
                    pass
            return len(self._entries)

    def get(self, chunk: str) -> Optional[str]:
        """Look up cached result for a raw chunk string."""
        h = self.key_for(chunk)
        with self._lock:
            return self._entries.get(h)

    def get_by_key(self, key: str) -> Optional[str]:
        """Look up cached result directly by precomputed hash key."""
        with self._lock:
            return self._entries.get(key)

    def has(self, chunk: str) -> bool:
        """Return True if a completed result exists for `chunk`."""
        h = self.key_for(chunk)
        with self._lock:
            return h in self._entries

    def put(
        self,
        chunk: str,
        result: str,
        *,
        index: int = 0,
        meta: Optional[Dict[str, Any]] = None,
        key: Optional[str] = None,
    ) -> str:
        """Atomically record a completed chunk result in memory and append to JSONL."""
        h = key or self.key_for(chunk)
        record: Dict[str, Any] = {"i": index, "hash": h, "result": result}
        if meta:
            record["meta"] = meta
        line = json.dumps(record, ensure_ascii=False) + "\n"

        with self._lock:
            self._entries[h] = result
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                prefix = ""
                if self._needs_newline_repair:
                    prefix = "\n"
                    self._needs_newline_repair = False
                elif self.path.is_file() and self.path.stat().st_size > 0:
                    try:
                        with open(self.path, "rb") as chk_fh:
                            chk_fh.seek(-1, os.SEEK_END)
                            if chk_fh.read(1) != b"\n":
                                prefix = "\n"
                    except OSError:
                        pass
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(prefix + line)
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
        return h

    def clear(self) -> None:
        """Clear in-memory cache and remove the checkpoint file on disk."""
        with self._lock:
            self._entries.clear()
            self._skipped_corrupt_lines = 0
            self._unlink_locked()

    def cleanup(self) -> None:
        """Delete the checkpoint file on disk after a successful full run."""
        with self._lock:
            self._unlink_locked()

    def _unlink_locked(self) -> None:
        if self.path is not None:
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._entries.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with self._lock:
            return key in self._entries
