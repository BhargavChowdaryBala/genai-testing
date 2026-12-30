from dataclasses import dataclass
from math import fsum, sqrt
from pathlib import Path
from typing import Sequence

from google import genai

SUPPORTED_EXTENSIONS = {".md", ".txt"}
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash"
CHUNK_SIZE_WORDS = 220
CHUNK_OVERLAP_WORDS = 40
EMBEDDING_BATCH_SIZE = 100


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    number: int
    text: str
    embedding: Sequence[float]


def chunk_text(
    text: str,
    chunk_size_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be greater than zero.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be non-negative and smaller than chunk_size_words.")

    words = text.split()
    if not words:
        return []

    chunks = []
    step = chunk_size_words - overlap_words
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size_words]))
        if start + chunk_size_words >= len(words):
            break
        start += step
    return chunks


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have the same dimensions.")

    left_norm = sqrt(fsum(value * value for value in left))
    right_norm = sqrt(fsum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0

    dot_product = fsum(a * b for a, b in zip(left, right))
    return dot_product / (left_norm * right_norm)


class RAGApplication:
    def __init__(
        self,
        client: genai.Client,
        docs_dir: Path,
        top_k: int = 4,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        self.client = client
        self.docs_dir = docs_dir.expanduser().resolve()
        self.top_k = top_k
        self.chunks: list[DocumentChunk] = []

    def index_documents(self) -> tuple[int, int]:
        if not self.docs_dir.is_dir():
            raise FileNotFoundError(f"Document directory not found: {self.docs_dir}")

        files = sorted(
            path
            for path in self.docs_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(
                f"No .txt or .md documents found in {self.docs_dir}"
            )

        pending: list[tuple[str, int, str]] = []
        for path in files:
            text = path.read_text(encoding="utf-8")
            relative_source = path.relative_to(self.docs_dir).as_posix()
            pending.extend(
                (relative_source, number, chunk)
                for number, chunk in enumerate(chunk_text(text), start=1)
            )

        if not pending:
            raise ValueError(f"No text content found in documents under {self.docs_dir}")

        indexed: list[DocumentChunk] = []
        for start in range(0, len(pending), EMBEDDING_BATCH_SIZE):
            batch = pending[start : start + EMBEDDING_BATCH_SIZE]
            response = self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[text for _, _, text in batch],
            )
            embeddings = response.embeddings
            if embeddings is None or len(embeddings) != len(batch):
                raise RuntimeError("Gemini returned an unexpected number of embeddings.")

            for (source, number, text), embedding in zip(batch, embeddings):
                if embedding.values is None:
                    raise RuntimeError(f"Gemini returned an empty embedding for {source}.")
                indexed.append(
                    DocumentChunk(source, number, text, embedding.values)
                )

        self.chunks = indexed
        return len(files), len(indexed)

    def answer(self, question: str) -> tuple[str, list[str]]:
        if not self.chunks:
            raise RuntimeError("Index documents before asking a question.")
        if not question.strip():
            raise ValueError("Question must not be empty.")

        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question,
        )
        if not response.embeddings or response.embeddings[0].values is None:
            raise RuntimeError("Gemini returned an empty query embedding.")
        query_embedding = response.embeddings[0].values

        retrieved = sorted(
            self.chunks,
            key=lambda chunk: cosine_similarity(chunk.embedding, query_embedding),
            reverse=True,
        )[: self.top_k]
        context = "\n\n".join(
            f"[{citation}] Source: {chunk.source}, chunk {chunk.number}\n{chunk.text}"
            for citation, chunk in enumerate(retrieved, start=1)
        )
        prompt = (
            "Answer the question using only the provided document context. "
            "If the context does not contain the answer, say you do not know. "
            "Cite supporting context with its bracketed number, such as [1].\n\n"
            f"Document context:\n{context}\n\n"
            f"Question: {question}"
        )
        generation = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
        if not generation.text:
            raise RuntimeError("Gemini returned an empty answer.")

        sources = [
            f"[{citation}] {chunk.source} (chunk {chunk.number})"
            for citation, chunk in enumerate(retrieved, start=1)
        ]
        return generation.text, sources