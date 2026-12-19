"""Paragraph chunking: one chunk per blank-line-separated block, id = '<doc>#<paragraph index>'."""
from __future__ import annotations
import hashlib
import re
from typing import List

from ..schemas import Chunk


def chunk_text(doc_id: str, version_id: str, text: str) -> List[Chunk]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [Chunk(f"{doc_id}#{i}", doc_id, version_id, p, hashlib.sha256(p.encode()).hexdigest()[:16])
            for i, p in enumerate(paras)]
