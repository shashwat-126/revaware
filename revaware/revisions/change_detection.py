from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..ingestion.version_store import Corpus
from .semantic_diff import jaccard


@dataclass
class ChunkDiff:
    added: List[str] = field(default_factory=list)                  # new chunk ids
    deleted: List[str] = field(default_factory=list)                # old chunk ids
    modified: List[Tuple[str, str]] = field(default_factory=list)   # (old id, new id)
    unchanged: List[Tuple[str, str]] = field(default_factory=list)
    id_map: Dict[str, str] = field(default_factory=dict)            # old id -> new id

    @property
    def empty(self) -> bool:
        return not self.added and not self.deleted and not self.modified

    @property
    def deleted_ids(self) -> set:
        return set(self.deleted)

    @property
    def modified_old_ids(self) -> set:
        return {o for o, _ in self.modified}

    @property
    def modified_new_ids(self) -> set:
        return {n for _, n in self.modified}

    def summary(self) -> dict:
        return dict(added=len(self.added), deleted=len(self.deleted), modified=len(self.modified),
                    unchanged=len(self.unchanged))


def diff_corpora(old: Corpus, new: Corpus, sim_threshold: float = 0.6) -> ChunkDiff:
    """Hash match on stable ids first; unmatched chunks are re-paired within a document by text similarity
    (handles renumbering after an insertion/deletion)."""
    d = ChunkDiff()
    um_old: List[str] = []
    for oid, oc in old.chunks.items():
        nc = new.chunks.get(oid)
        if nc is None:
            um_old.append(oid)
            continue
        d.id_map[oid] = oid
        (d.unchanged if nc.content_hash == oc.content_hash else d.modified).append((oid, oid))
    um_new = [nid for nid in new.chunks if nid not in old.chunks]
    free_new = set(um_new)
    for oid in um_old:
        best, bs = None, 0.0
        for nid in um_new:
            if nid not in free_new or new.chunks[nid].doc_id != old.chunks[oid].doc_id:
                continue
            s = jaccard(old.chunks[oid].text, new.chunks[nid].text)
            if s > bs:
                best, bs = nid, s
        if best is not None and bs >= sim_threshold:
            free_new.discard(best)
            d.id_map[oid] = best
            same = new.chunks[best].content_hash == old.chunks[oid].content_hash
            (d.unchanged if same else d.modified).append((oid, best))
        else:
            d.deleted.append(oid)
    d.added = [n for n in um_new if n in free_new]
    return d
