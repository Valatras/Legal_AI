"""Step 4 - Retrieval: combines the BM25 and the vector search (hybrid search)."""

import math
from collections.abc import Sequence

from chromadb.api.models.Collection import Collection

from ia.RAG.step2_chuncking.chuncking import Chunk
from ia.RAG.step3_indexing.BM25_indexing import retrieve_bm25
from ia.RAG.step3_indexing.dense_indexing import Embed, Match, retrieve

# Usual RRF constant: a larger k gives less weight to the very first ranks.
RRF_K = 60
# Passages taken from each search before fusion.
CANDIDATES = 20


def rrf(rankings: Sequence[Sequence[Match]], k: int = RRF_K) -> list[Match]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank); the returned score is that total.

    Ties (frequent when two lists swap their first passages) are broken by the rank in the
    first list, then in the second, etc.
    """
    scores: dict[str, float] = {}
    ranks: dict[str, list[float]] = {}
    chunks: dict[str, Chunk] = {}
    for position, ranking in enumerate(rankings):
        for rank, match in enumerate(ranking, 1):
            id_ = match.chunk.id
            # The same passage found by both searches adds up both scores.
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(id_, [math.inf] * len(rankings))[position] = rank
            chunks.setdefault(id_, match.chunk)
    # Best score first; round() avoids float noise turning a tie into a difference.
    order = sorted(scores, key=lambda id_: (-round(scores[id_], 12), ranks[id_]))
    return [Match(chunks[id_], scores[id_]) for id_ in order]


def hybrid_retrieve(
    collection: Collection,
    question: str,
    k: int,
    embed: Embed,
    where: dict | None = None,
    candidates: int = CANDIDATES,
) -> list[Match]:
    """Fuses the BM25 and vector candidates (same filter) and keeps the first k.

    BM25 is passed first: on a tie, the exact term match wins.
    """
    # Always asks each search for at least k passages.
    n = max(candidates, k)
    lexical = retrieve_bm25(collection, question, n, where)
    dense = retrieve(collection, question, n, embed, where)
    return rrf([lexical, dense])[:k]

