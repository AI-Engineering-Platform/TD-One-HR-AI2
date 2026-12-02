"""Build the search index: load, chunk, tag each chunk's audience, embed.

Every setting comes from project/config.py. Call ``get_index()``: it builds the index
once per process and returns the same one after that.
"""

from __future__ import annotations

import csv
import json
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
    GOLD_SET_PATH,
    ROLE_OF_AUDIENCE,
)
from project.pipeline.stage1 import in_stage1_corpus


@dataclass(frozen=True)
class Index:
    """Chunks and their vectors, in the same order (row i is chunks[i])."""

    chunks: list[dict[str, Any]]  # chunk_id, doc_id, audience, text, start, end
    vectors: np.ndarray  # shape (chunks, 384), normalised, so a dot product is the cosine
    embedder: SentenceTransformerEmbedder  # search.py encodes questions with the same model


def load_register() -> dict[str, dict[str, str]]:
    """Read the corpus register (policy_register.csv), keyed by doc_id."""
    with (CORPUS_DIR / "policy_register.csv").open(encoding="utf-8") as handle:
        return {row["doc_id"]: row for row in csv.DictReader(handle)}


def load_documents(register: dict[str, dict[str, str]]) -> list[Any]:
    """Load the DOC_IDS documents, or the Stage 1 corpus when DOC_IDS is None."""
    if DOC_IDS is not None:
        wanted = set(DOC_IDS)
    else:
        wanted = {doc_id for doc_id in register if in_stage1_corpus(doc_id, register)}
    documents = [d for d in load_folder(CORPUS_DIR) if d.doc_id in wanted]
    missing = wanted - {d.doc_id for d in documents}
    if missing:
        raise FileNotFoundError(f"{len(missing)} documents not found in {CORPUS_DIR}: {sorted(missing)}")
    return documents


def check_gold_offsets(documents: list[Any], gold_rows: list[dict[str, Any]]) -> None:
    """Stop if any gold quote in a loaded document no longer sits at its offsets.

    The gold set marks answers by character offsets, so a changed corpus file would
    move them and hit@5 would drop with no error. Evidence in documents that aren't
    loaded is skipped.
    """
    text_of = {d.doc_id: d.text for d in documents}
    moved = [
        f"{row['query_id']} {e['doc_id']} [{e['start']}:{e['end']}]"
        for row in gold_rows
        for e in row["evidence"]
        if e["doc_id"] in text_of and text_of[e["doc_id"]][e["start"] : e["end"]] != e["quote"]
    ]
    if moved:
        raise ValueError(f"{len(moved)} gold quotes no longer match the corpus text: {moved}")


def load_gold_rows() -> list[dict[str, Any]]:
    """Read every row of the gold set."""
    with GOLD_SET_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_chunks(documents: list[Any], register: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Cut fixed-width chunks, each tagged with the role allowed to see its document."""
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
    """Build the index once (about 10 seconds for the 13 Day 1 documents)."""
    register = load_register()
    documents = load_documents(register)
    check_gold_offsets(documents, load_gold_rows())
    chunks = build_chunks(documents, register)
    embedder = SentenceTransformerEmbedder(EMBED_MODEL)
    vectors = np.array(embedder.encode([c["text"] for c in chunks]))
    return Index(chunks, vectors, embedder)


if __name__ == "__main__":
    from collections import Counter

    index = get_index()
    print(f"documents: {len({c['doc_id'] for c in index.chunks})}")
    print(f"chunks: {len(index.chunks)}   vectors: {index.vectors.shape}")
    print("audience:", dict(Counter(c["audience"] for c in index.chunks)))
    print("first chunk:", index.chunks[0]["chunk_id"])
