"""Step 3a - Dense indexing: stores the passages and their vectors in Chroma."""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import chromadb
from chromadb.api.models.Collection import Collection

from ia.RAG.step2_chuncking.chuncking import Chunk

# Any function that turns a list of texts into a list of vectors (here: Mistral embeddings).
Embed = Callable[[list[str]], list[list[float]]]
DEFAULT_INDEX = Path(".legal_ai/chroma")  # folder where Chroma saves the index
COLLECTION = "passages"  # name of the Chroma collection
BATCH = 32  # passages sent to the embedding API per call
# Chunk fields stored as Chroma metadata (None values are omitted: Chroma rejects them).
_FIELDS = ("chunk_id", "source_id", "article", "version_date", "langue", "page_fin", "titre")


class Match(NamedTuple):
    """A passage found by a search, with its score (higher is better)."""

    chunk: Chunk
    score: float


def _metadata(chunk: Chunk) -> dict:
    """Chunk -> Chroma metadata dict (fields with a None value are left out)."""
    metadata: dict = {"source": chunk.source}
    if chunk.page is not None:
        metadata["page"] = chunk.page
    metadata.update((name, getattr(chunk, name)) for name in _FIELDS if getattr(chunk, name) is not None)
    return metadata


def _chunk(id_: str, metadata: dict, document: str) -> Chunk:
    """Chroma record -> Chunk (the reverse of _metadata)."""
    return Chunk(
        id_, metadata["source"], metadata.get("page"), document,
        **{name: metadata.get(name) for name in _FIELDS},
    )


def load_index(path: Path) -> Collection:
    """Opens (or creates) the Chroma collection."""
    # PersistentClient saves the index on disk, so it survives between runs.
    client = chromadb.PersistentClient(path=str(path.resolve()))
    return client.get_or_create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        # Cosine distance; no embedding function: the vectors are computed by us (embed).
        embedding_function=None,
    )


def build_index(path: Path, chunks: list[Chunk], embed: Embed) -> None:
    """Adds the chunks to the collection. The ID depends on the text, so a chunk already
    indexed keeps its stored vector (no new embedding call); only its metadata is refreshed."""
    collection = load_index(path)
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        # Reuses the vectors already in the index, and only embeds the new passages.
        stored = collection.get(ids=[chunk.id for chunk in batch], include=["embeddings"])
        vectors = dict(zip(stored["ids"], stored["embeddings"]))
        missing = [chunk for chunk in batch if chunk.id not in vectors]
        if missing:
            vectors.update(zip((chunk.id for chunk in missing), embed([chunk.text for chunk in missing])))
        # upsert = insert, or update if the id already exists.
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            embeddings=[vectors[chunk.id] for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[_metadata(chunk) for chunk in batch],
        )
    # Imported here: BM25_indexing imports this module.
    from ia.RAG.step3_indexing.BM25_indexing import clear_cache
    clear_cache()


def retrieve(
    collection: Collection, question: str, k: int, embed: Embed, where: dict | None = None
) -> list[Match]:
    """Finds the k passages closest to the question, with an optional Chroma filter."""
    # Chroma returns lists of lists (one list per query vector); we send one, hence [0].
    result = collection.query(
        query_embeddings=embed([question]), n_results=k, where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        # Cosine distance -> similarity: 1 means identical, 0 unrelated.
        Match(_chunk(id_, metadata, document), 1.0 - distance)
        for id_, metadata, document, distance in zip(
            result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0],
            strict=True,
        )
    ]
