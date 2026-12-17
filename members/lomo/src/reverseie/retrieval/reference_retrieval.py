"""Config-driven in-domain reference retrieval for the complex-referenced Base mode.

Reuses the repo's BGE dense retriever (``BAAI/bge-small-en-v1.5`` via fastembed,
cosine). An index is built per corpus domain once and cached; a reference is
retrieved with a query assembled from the source record's scalar field values.
The retriever distinguishes ``NO_REFERENCE`` (no corpus / no matching hit after
self-match exclusion) from a real retrieval failure (dependency exception, which
raises :class:`ReferenceRetrievalError`). fastembed/numpy are imported lazily so
the formal pipeline works without the optional ``corpus`` extra when reference
is disabled.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class ReferenceRetrievalError(RuntimeError):
    """A dependency-level retrieval failure, distinct from a graceful no-match."""


def load_corpus(domain: str, corpus_root: str | Path) -> list[dict]:
    path = Path(corpus_root) / domain / "cleaned" / "corpus.jsonl"
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(json.loads(line))
    return docs


def query_from_record(fields: dict[str, Any]) -> str:
    """Assemble a retrieval query from a source record's scalar field values."""
    parts = []
    for value in fields.values():
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            parts.append(str(value))
    return " ".join(parts)


def build_domain_index(documents: list[dict], model_name: str = DEFAULT_MODEL) -> dict:
    from fastembed import TextEmbedding

    import numpy as np

    model = TextEmbedding(
        model_name=model_name, cache_dir=".cache/corpus_probe",
        providers=["CPUExecutionProvider"], threads=8,
    )
    texts = [d["text"] for d in documents]
    vectors = np.asarray(list(model.passage_embed(texts, batch_size=32)), dtype="float32")
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return {
        "vectors": vectors / norm,
        "doc_ids": [d["doc_id"] for d in documents],
        "doc_by_id": {d["doc_id"]: d for d in documents},
        "model": model_name,
        "n_docs": len(documents),
    }


def retrieve_reference(query: str, index: dict, source_doc_id: str, top_k: int = 1) -> dict | None:
    """Return the top hit (excluding the source document itself) or None."""
    from fastembed import TextEmbedding

    import numpy as np

    model = TextEmbedding(
        model_name=index["model"], cache_dir=".cache/corpus_probe",
        providers=["CPUExecutionProvider"], threads=2,
    )
    q_vec = np.asarray(list(model.query_embed([query], batch_size=32)), dtype="float32")
    q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
    q_norm[q_norm == 0] = 1.0
    sim = (q_vec / q_norm) @ index["vectors"].T
    order = np.argsort(-sim[0])
    for j in order:
        doc_id = index["doc_ids"][j]
        if doc_id == source_doc_id:
            continue
        d = index["doc_by_id"][doc_id]
        return {
            "rank": 1,
            "doc_id": doc_id,
            "score": float(sim[0][j]),
            "title": d.get("title", ""),
            "source": d.get("source"),
            "text": d["text"],
        }
    return None


class ReferenceStore:
    """Caches domain corpora and their BGE indices, keyed by corpus domain."""

    def __init__(self, corpus_root: str | Path, model: str = DEFAULT_MODEL):
        self.corpus_root = Path(corpus_root)
        self.model = model
        self._index: dict[str, dict] = {}

    def index_for(self, corpus_domain: str) -> dict | None:
        if corpus_domain in self._index:
            return self._index[corpus_domain]
        path = self.corpus_root / corpus_domain / "cleaned" / "corpus.jsonl"
        if not path.exists():
            return None
        docs = load_corpus(corpus_domain, self.corpus_root)
        if not docs:
            return None
        self._index[corpus_domain] = build_domain_index(docs, model_name=self.model)
        return self._index[corpus_domain]


class ReferenceRetriever:
    """Resolve an in-domain reference text for a source, with explicit failure modes.

    ``retrieve`` never raises for a graceful no-reference (no domain mapping, no
    corpus, or no hit after self-match exclusion); it returns ``NO_REFERENCE``
    with a reason. A real dependency failure raises :class:`ReferenceRetrievalError`.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.corpus_root = self.config.get("corpus_root", "data/corpora/ie_expansion")
        self.model = self.config.get("model", DEFAULT_MODEL)
        self.top_k = int(self.config.get("top_k", 1))
        self.domain_map = dict(self.config.get("domain_map") or {})
        self.on_missing = self.config.get("on_missing", "reject")
        self._store: ReferenceStore | None = None

    def _store(self) -> ReferenceStore:
        if self._store is None:
            self._store = ReferenceStore(self.corpus_root, model=self.model)
        return self._store

    def retrieve(self, source) -> dict[str, Any]:
        """Return ``{status, reference, reason}``; status is ``FOUND`` or ``NO_REFERENCE``."""
        corpus_domain = self.domain_map.get(source.domain)
        if corpus_domain is None:
            return {"status": "NO_REFERENCE", "reference": None, "reason": "NO_CORPUS_DOMAIN"}
        try:
            index = self._store().index_for(corpus_domain)
        except ReferenceRetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001 — retrieval failure is a hard, distinct signal
            raise ReferenceRetrievalError("REFERENCE_RETRIEVAL_FAILED") from exc
        if index is None:
            return {"status": "NO_REFERENCE", "reference": None, "reason": "NO_CORPUS"}
        fields = {k: v for rec in source.records for k, v in rec.items() if not k.startswith("_")}
        query = query_from_record(fields)
        record_key = source.records[0].get("_record_key", source.source_id) if source.records else source.source_id
        try:
            hit = retrieve_reference(query, index, record_key, top_k=self.top_k)
        except Exception as exc:  # noqa: BLE001
            raise ReferenceRetrievalError("REFERENCE_RETRIEVAL_FAILED") from exc
        if hit is None:
            return {"status": "NO_REFERENCE", "reference": None, "reason": "NO_MATCHING_REFERENCE"}
        return {"status": "FOUND", "reference": hit, "reason": None}
