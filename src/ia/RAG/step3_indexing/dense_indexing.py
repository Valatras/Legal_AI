from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import chromadb
from chromadb.api.models.Collection import Collection

from src.ia.RAG.step2_chuncking.chuncking import Chunk

Embed = Callable[[list[str]], list[list[float]]]
DEFAULT_INDEX = Path(".legal_ai/chroma")
COLLECTION = "passages"
BATCH = 32
# Chunk fields stored as Chroma metadata (None values are omitted: Chroma rejects them).
_FIELDS = ("chunk_id", "source_id", "article", "version_date", "langue", "page_fin", "titre")


class Match(NamedTuple):
    chunk: Chunk
    score: float


def _metadata(chunk: Chunk) -> dict:
    metadata: dict = {"source": chunk.source}
    if chunk.page is not None:
        metadata["page"] = chunk.page
    metadata.update((name, getattr(chunk, name)) for name in _FIELDS if getattr(chunk, name) is not None)
    return metadata


def _chunk(id_: str, metadata: dict, document: str) -> Chunk:
    return Chunk(
        id_, metadata["source"], metadata.get("page"), document,
        **{name: metadata.get(name) for name in _FIELDS},
    )


def load_index(path: Path) -> Collection:
    """Opens (or creates) the Chroma collection."""
    client = chromadb.PersistentClient(path=str(path.resolve()))
    return client.get_or_create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def build_index(path: Path, chunks: list[Chunk], embed: Embed) -> None:
    """Adds the chunks to the collection. The ID depends on the text, so a chunk already
    indexed keeps its stored vector (no new embedding call); only its metadata is refreshed."""
    collection = load_index(path)
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        stored = collection.get(ids=[chunk.id for chunk in batch], include=["embeddings"])
        vectors = dict(zip(stored["ids"], stored["embeddings"]))
        missing = [chunk for chunk in batch if chunk.id not in vectors]
        if missing:
            vectors.update(zip((chunk.id for chunk in missing), embed([chunk.text for chunk in missing])))
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            embeddings=[vectors[chunk.id] for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[_metadata(chunk) for chunk in batch],
        )
    # Imported here: BM25_indexing imports this module.
    from src.ia.RAG.step3_indexing.BM25_indexing import clear_cache
    clear_cache()


def retrieve(
    collection: Collection, question: str, k: int, embed: Embed, where: dict | None = None
) -> list[Match]:
    """Finds the k passages closest to the question, with an optional Chroma filter."""
    result = collection.query(
        query_embeddings=embed([question]), n_results=k, where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        Match(_chunk(id_, metadata, document), 1.0 - distance)
        for id_, metadata, document, distance in zip(
            result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0],
            strict=True,
        )
    ]
