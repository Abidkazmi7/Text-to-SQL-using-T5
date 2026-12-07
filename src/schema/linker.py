from sentence_transformers import SentenceTransformer, util
import numpy as np
import re
import itertools
from dataclasses import dataclass
from collections import defaultdict


from src.schema.graph import SchemaGraph

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MIN_SIMILARITY = 0.5
DEFAULT_MAX_NGRAM = 2
DEFAULT_TOP_K_PER_SPAN = 5

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")

STOP_WORDS = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "for",
    "with",
    "by",
    "is",
    "are",
    "all",
}


@dataclass
class LinkCandidate:
    question_span: str
    element_type: str
    schema_element: str
    similarity: float


def _ngrams(tokens: list[str], max_n: int = 2) -> list[str]:
    out = []
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return out


class EmbeddingEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """encodes a batch of strings into an (n, dim) array"""
        if not texts:
            dim = self.model.get_embedding_dimension()
            return np.empty((0, dim), dtype=np.float32)

        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    def encode_one(self, text: str) -> np.ndarray:
        """encodes a single string into a (dim,) array"""
        return self.encode([text])[0]


@dataclass
class _SchemaEmbeddingCache:
    """One database's schema elements and their embeddings. Immutable —
    a new cache instance replaces the old one on rebuild, rather than being
    mutated in place."""

    db_id: str
    elements: list[str]
    embeddings: np.ndarray  # shape: (n_elements, embedding_dim)


class SchemaEmbeddingIndex:
    """A cache of schema embeddings for multiple databases"""

    def __init__(self, encoder: EmbeddingEncoder):
        self._encoder = encoder
        self._cache: dict[str, _SchemaEmbeddingCache] = {}

    @staticmethod
    def _extract_elements(graph: SchemaGraph) -> list[str]:
        """Flattens a SchemaGraph into 'table' and 'table column' strings."""
        elements: list[str] = []
        for table in graph.tables:
            elements.append(table.name)
            for column in table.columns:
                elements.append(f"{table.name} {column.name}")
        return elements

    def build(self, graph: SchemaGraph) -> None:
        if self._cache is not None and graph.db_id in self._cache:
            return  # already built

        elements = self._extract_elements(graph)
        embeddings = self._encoder.encode(elements)

        self._cache[graph.db_id] = _SchemaEmbeddingCache(
            db_id=graph.db_id, elements=elements, embeddings=embeddings
        )

    def search(
        self,
        db_id: str,
        query_embedding: np.ndarray,
        top_k: int = DEFAULT_TOP_K_PER_SPAN,
    ) -> list[tuple[str, float]]:
        """Returns the top-k schema elements and their cosine similarity scores."""
        if db_id not in self._cache:
            raise ValueError("SchemaEmbeddingIndex has not been built yet.")

        scores = util.cos_sim(query_embedding, self._cache[db_id].embeddings)[0]
        k = min(top_k, len(self._cache[db_id].elements))
        top_k_indices = np.argsort(-scores.numpy())[:k]
        return [
            (self._cache[db_id].elements[i], float(scores[i])) for i in top_k_indices
        ]


class EmbeddingSchemaLinker:
    """
    question -> ranked LinkCandidate list.

    Pipeline: question -> tokenize -> n-grams spans -> embed each span -> search schema embeddings -> return top-k candidates per span -> keep best per schema element
    """

    def __init__(
        self,
        encoder: EmbeddingEncoder | None = None,
        index: SchemaEmbeddingIndex | None = None,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        max_ngram: int = DEFAULT_MAX_NGRAM,
        top_k_per_span: int = DEFAULT_TOP_K_PER_SPAN,
    ):
        self._encoder = encoder or EmbeddingEncoder()
        self._index = index or SchemaEmbeddingIndex(self._encoder)
        self.min_similarity = min_similarity
        self.max_ngram = max_ngram
        self.top_k_per_span = top_k_per_span

    def link(self, question: str, graph: SchemaGraph) -> list[LinkCandidate]:
        self._index.build(graph)

        tokens = _TOKEN_PATTERN.findall(question.lower())
        tokens = [t for t in tokens if t not in STOP_WORDS]
        spans = _ngrams(tokens, max_n=self.max_ngram)
        span_embeddings = self._encoder.encode(spans)

        candidates: list[LinkCandidate] = []
        for span, span_embedding in zip(spans, span_embeddings):
            top_k_results = self._index.search(
                graph.db_id, span_embedding, top_k=self.top_k_per_span
            )

            for schema_element, score in top_k_results:
                if score >= self.min_similarity:
                    element_type = "table" if " " not in schema_element else "column"
                    candidates.append(
                        LinkCandidate(
                            span, element_type, schema_element, round(score, 3)
                        )
                    )

        # Keep the highest-similarity candidate per schema element.
        best: dict[str, LinkCandidate] = {}
        for c in candidates:
            if (
                c.schema_element not in best
                or c.similarity > best[c.schema_element].similarity
            ):
                best[c.schema_element] = c

        return sorted(best.values(), key=lambda c: -c.similarity)

    def relevant_tables(self, question, graph, top_k=4):
        candidates = self.link(question, graph)

        scores = defaultdict(float)

        for c in candidates:
            if c.element_type == "table":
                table = c.schema_element
            else:
                table = c.schema_element.split()[0]

            scores[table] += c.similarity

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [table for table, _ in ranked[:top_k]]


class GraphAwareSchemaLinker(EmbeddingSchemaLinker):
    """
    Extends EmbeddingSchemaLinker to perform graph-aware table expansion.
    It retrieves the top-k anchor tables semantically, and then finds the shortest
    path in the schema graph between all pairs of anchor tables to include bridge tables.
    """

    def relevant_tables(self, question: str, graph: SchemaGraph, top_k: int = 4) -> list[str]:
        # Get semantic anchor tables from base class
        anchor_tables = super().relevant_tables(question, graph, top_k)

        if not anchor_tables:
            return []

        # Graph Expansion
        expanded_tables = set(anchor_tables)

        # Check shortest path between every pair of anchor tables
        for table_a, table_b in itertools.combinations(anchor_tables, 2):
            path = graph.shortest_path(table_a, table_b)
            if path:
                expanded_tables.update(path)

        result = list(anchor_tables)
        for table in expanded_tables:
            if table not in result:
                result.append(table)

        return result