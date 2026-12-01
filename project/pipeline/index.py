"""Build the search index: load the documents, chunk them, tag each chunk's audience, embed.

Every setting comes from project/config.py. Call ``get_index()``: it builds the index
once per process and returns the same one after that.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from aieng.advanced_rag.corpora.chunking import chunk_document
from aieng.advanced_rag.evaluation.synthetic.replay import load_folder
from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder

from project.config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CORPUS_DIR,
    DOC_IDS,
    EMBED_MODEL,
    ROLE_OF_AUDIENCE,
)


@dataclass(frozen=True)
class Index:
    """Chunks and their vectors, in the same order (row i of ``vectors`` is ``chunks[i]``)."""

    chunks: list[dict[str, Any]]  # chunk_id, doc_id, audience, text, start, end
    vectors: np.ndarray  # shape (chunks, 384), normalised, so a dot product is the cosine
    embedder: SentenceTransformerEmbedder  # search.py encodes questions with the same model


def load_register() -> dict[str, dict[str, str]]:
    """The corpus register (policy_register.csv), keyed by doc_id."""
    with (CORPUS_DIR / "policy_register.csv").open(encoding="utf-8") as handle:
        return {row["doc_id"]: row for row in csv.DictReader(handle)}


def load_documents(register: dict[str, dict[str, str]]) -> list[Any]:
    """The documents named in DOC_IDS, or every registered document when DOC_IDS is None."""
    wanted = set(DOC_IDS) if DOC_IDS is not None else set(register)
    documents = [d for d in load_folder(CORPUS_DIR) if d.doc_id in wanted]
    missing = wanted - {d.doc_id for d in documents}
    if missing:
        raise FileNotFoundError(f"{len(missing)} documents not found in {CORPUS_DIR}: {sorted(missing)}")
    return documents


def build_chunks(documents: list[Any], register: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Fixed-width character chunks, each tagged with the role allowed to see its document."""
    chunks = []
    for document in documents:
        audience = ROLE_OF_AUDIENCE[register[document.doc_id]["audience"]]
        for chunk in chunk_document(
            document.doc_id, document.text, chunk_chars=CHUNK_CHARS, overlap_chars=CHUNK_OVERLAP
        ):
            chunks.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "audience": audience,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                }
            )
    return chunks


@lru_cache(maxsize=1)
def get_index() -> Index:
    """Build the index once: about 10 seconds on a laptop CPU for the 13 Day 1 documents."""
    register = load_register()
    chunks = build_chunks(load_documents(register), register)
    embedder = SentenceTransformerEmbedder(EMBED_MODEL)
    vectors = np.array(embedder.encode([c["text"] for c in chunks]))
    return Index(chunks, vectors, embedder)


if __name__ == "__main__":
    from collections import Counter

    index = get_index()
    print(f"chunks: {len(index.chunks)}   vectors: {index.vectors.shape}")
    print("audience:", dict(Counter(c["audience"] for c in index.chunks)))
    print("first chunk:", index.chunks[0]["chunk_id"])
