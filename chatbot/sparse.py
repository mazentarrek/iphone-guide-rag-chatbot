"""BM25 keyword vectors for hybrid search, computed in plain Python.

Dense embeddings match meaning, which is why "share my internet with my
laptop" finds Personal Hotspot. But a few words carry little meaning, and
short queries in the guide's own wording ("Shake to undo") can miss. Keyword
search is strong exactly there, so the index stores both and Qdrant merges the
two rankings (hybrid search).

BM25 scores a chunk for a query word by two things:
- how often the word appears in the chunk, with diminishing returns, relative
  to the chunk's length (computed here, stored as the sparse vector's values);
- how rare the word is across all chunks (IDF): "undo" says more than
  "iphone". Qdrant computes this itself from the collection (`Modifier.IDF`),
  so it stays correct without storing corpus statistics here.

A sparse vector lists only the words a text contains: `indices` are word ids
(a stable hash of the word) and `values` their weights. No model download is
needed, unlike FastEmbed's BM25.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from langchain_qdrant import SparseEmbeddings, SparseVector

SPARSE_VECTOR_NAME = "bm25"

# Standard BM25 parameters: K1 controls how fast repeated words stop adding
# weight, B how much long chunks are penalised for containing more words.
K1 = 1.2
B = 0.75

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
# Words too common to tell chunks apart. Question words matter: "How do I"
# would otherwise match every chunk that explains how to do something.
STOPWORDS = frozenset(
    # One string split into words reads better than 60 one-word lines.
    """a about an and are as at be by can could do does for from had has have
    how i if in into is it its me my of on or our so than that the their them
    then there these they this to up was we what when where which who why will
    with would you your""".split()  # noqa: SIM905
)
MARKUP = ("[icon]", "**", "###")  # added by the loader and chunker, not words


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens without stopwords, plurals made singular.

    The same function runs on chunks and queries, so "timers" in a chunk and
    "timer" in a question become the same token.
    """
    for marker in MARKUP:
        text = text.replace(marker, " ")
    tokens = []
    for token in TOKEN_PATTERN.findall(text.lower()):
        if len(token) < 2 or token in STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]  # "timers" -> "timer", but "access" stays
        tokens.append(token)
    return tokens


def token_id(token: str) -> int:
    """Stable 32-bit id for a word (Python's hash() changes between runs)."""
    return zlib.crc32(token.encode())


def _sparse(weights: dict[int, float]) -> SparseVector:
    indices = sorted(weights)
    return SparseVector(indices=indices, values=[weights[i] for i in indices])


class BM25SparseEmbeddings(SparseEmbeddings):
    """Turns texts into BM25 sparse vectors for Qdrant (with `Modifier.IDF`).

    Args:
        avg_doc_length: Average number of tokens per chunk in the collection,
            used to normalise chunk length. Only needed when embedding chunks
            (ingestion computes it over all chunks); queries don't use it.
    """

    def __init__(self, avg_doc_length: float | None = None) -> None:
        self.avg_doc_length = avg_doc_length

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        """BM25 term weights per chunk: frequency, saturated and length-normalised."""
        token_lists = [tokenize(text) for text in texts]
        average = self.avg_doc_length or (
            sum(len(tokens) for tokens in token_lists) / max(len(token_lists), 1)
        )
        vectors = []
        for tokens in token_lists:
            length_factor = 1 - B + B * len(tokens) / max(average, 1)
            weights: dict[int, float] = {}
            for token, count in Counter(tokens).items():
                weight = count * (K1 + 1) / (count + K1 * length_factor)
                weights[token_id(token)] = weights.get(token_id(token), 0) + weight
            vectors.append(_sparse(weights))
        return vectors

    def embed_query(self, text: str) -> SparseVector:
        """Weight 1 for each distinct query word; Qdrant multiplies in the IDF."""
        return _sparse({token_id(token): 1.0 for token in set(tokenize(text))})
