"""AyurParam answers generated earlier (on a GPU), reused by the CPU-only hosted demo.

Only the model's raw text is stored, with its citations already turned into passage IDs
(`[cite:SS-NI-06-2]`), so the cache does not depend on the order passages were retrieved in.
Retrieval, verification and the safety rules still run live on every request: a cached
sentence is shown only if it verifies against the passages retrieved now.

One JSON object per line; scripts/precompute_answers.py writes it.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


def cache_key(mode: str, question_block: str) -> str:
    """Mode + the exact question text given to the model (includes patient context)."""
    norm = " ".join(question_block.split()).casefold()
    return hashlib.sha256(f"{mode}\n{norm}".encode("utf-8")).hexdigest()[:24]


class AnswerCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict] = {}
        self._lock = threading.Lock()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.entries[e["key"]] = e  # later lines win

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, mode: str, question_block: str) -> dict | None:
        return self.entries.get(cache_key(mode, question_block))

    def put(self, mode: str, question_block: str, text: str, verse_ids: list[str], backend: str) -> dict:
        e = {
            "key": cache_key(mode, question_block),
            "mode": mode,
            "question": question_block,
            "text": text,
            "verse_ids": verse_ids,
            "generated_by": backend,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        }
        with self._lock:
            self.entries[e["key"]] = e
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        return e
