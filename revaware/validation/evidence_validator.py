from __future__ import annotations
from typing import List, Optional, Tuple
from ..schemas import Citation


def validate_citations(citations: List[Citation], corpus, id_map: Optional[dict] = None) -> Tuple[bool, List[str]]:
    """A citation is valid iff its chunk exists in the given version and still contains the cited span."""
    bad = []
    for c in citations:
        cid = (id_map or {}).get(c.chunk_id, c.chunk_id)
        ch = corpus.chunks.get(cid)
        if ch is None or c.span not in ch.text:
            bad.append(c.chunk_id)
    return (not bad), bad


def remap_citations(citations: List[Citation], id_map: dict, version_id: str) -> List[Citation]:
    return [Citation(id_map.get(c.chunk_id, c.chunk_id), version_id, c.span) for c in citations]
