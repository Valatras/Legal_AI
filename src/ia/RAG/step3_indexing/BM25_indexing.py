"""Step 3b - Lexical indexing: BM25 keyword search over the passages stored in Chroma."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from ia.RAG.step2_chuncking.chuncking import Chunk
from ia.RAG.step3_indexing.dense_indexing import Match, _chunk

# "article N" is repeated this many times so that a question naming an article finds it.
ARTICLE_WEIGHT = 3
# Keeps references whole ("37/2", "2014"); splits the rest into words.
_TOKEN = re.compile(r"\d+(?:/\d+)*|[a-z]+")

# transforms a passage into a string suitable for BM25 indexing: metadata header, then the passage.
def tokenize(text: str) -> list[str]:
    """Lowercase, without accents; article numbers such as "37/2" stay whole."""
    text = unicodedata.normalize("NFKD", text.lower())
    return _TOKEN.findall("".join(c for c in text if not unicodedata.combining(c)))


def bm25_text(chunk: Chunk) -> str:
    """Text indexed by BM25: metadata header, then the passage."""
    head = [(chunk.source_id or "").replace("_", " "), chunk.titre or ""]
    if chunk.article:
        head += [f"article {chunk.article}"] * ARTICLE_WEIGHT
    return " ".join([*head, chunk.text])


def matches_where(metadata: dict, where: dict | None) -> bool:
    """Evaluates in Python a simple Chroma filter ($and, $or, equality, $eq, $ne, $in, $nin).
    An unsupported operator matches nothing."""
    if not where:
        return True
    if "$and" in where:
        return all(matches_where(metadata, w) for w in where["$and"])
    if "$or" in where:
        return any(matches_where(metadata, w) for w in where["$or"])
    # Otherwise the filter is a single condition: {field: value} or {field: {operator: value}}.
    [(field, condition)] = where.items()
    value = metadata.get(field)
    if not isinstance(condition, dict):
        return value == condition
    [(operator, expected)] = condition.items()
    if operator == "$eq":
        return value == expected
    if operator == "$ne":
        return value != expected
    if operator == "$in":
        return value in expected
    if operator == "$nin":
        return value not in expected
    return False


class LexicalIndex:
    """BM25 index of the passages of a Chroma collection."""

    def __init__(self, ids: Sequence[str], metadatas: Sequence[dict], documents: Sequence[str]):
        # Passages and their metadata, in the same order as the BM25 corpus.
        self.chunks = [_chunk(i, m, d) for i, m, d in zip(ids, metadatas, documents, strict=True)]
        self.metadatas = list(metadatas)
        # One list of tokens per passage.
        corpus = [tokenize(bm25_text(chunk)) for chunk in self.chunks]
        # BM25Okapi rejects an empty corpus.
        self.bm25 = BM25Okapi(corpus) if corpus else None

    @classmethod
    def from_collection(cls, collection: Collection) -> LexicalIndex:
        """Builds the index from every passage of the Chroma collection."""
        data = collection.get(include=["documents", "metadatas"])
        return cls(data["ids"], data["metadatas"], data["documents"])

    def search(self, question: str, n: int, where: dict | None = None) -> list[Match]:
        """The n passages with the best BM25 score among those that pass the filter."""
        tokens = tokenize(question)
        if self.bm25 is None or not tokens:
            return []
        # One score per passage; 0 means no word in common with the question.
        scores = self.bm25.get_scores(tokens)
        # Keeps the passages that share a word and pass the filter, best score first.
        ranked = sorted(
            (i for i, metadata in enumerate(self.metadatas)
             if scores[i] > 0 and matches_where(metadata, where)),
            key=lambda i: -scores[i],
        )
        return [Match(self.chunks[i], float(scores[i])) for i in ranked[:n]]


# Building the BM25 index reads every passage: it is kept in memory and reused.
_CACHE: dict[tuple[str, int], LexicalIndex] = {}


def clear_cache() -> None:
    """Forgets the BM25 index; called after every (re)indexing."""
    _CACHE.clear()


def lexical_index(collection: Collection) -> LexicalIndex:
    """BM25 index of the collection, built once per process.

    The key is the collection's unique id (not its name, shared by every index) and its size;
    build_index also clears the cache, so a re-indexing that keeps the size rebuilds it too.
    """
    key = (str(collection.id), collection.count())
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = LexicalIndex.from_collection(collection)
    return _CACHE[key]


def retrieve_bm25(collection: Collection, question: str, k: int, where: dict | None = None) -> list[Match]:
    """Retrieves the k most relevant chunks for the question, using BM25."""
    index = lexical_index(collection)
    return index.search(question, k, where)
