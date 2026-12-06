"""Records passed between modules.

Ingest:   file -> PageRecord -> Chunk
Index:    Chunk + vector -> stored under Chunk.id
Retrieve: question -> list[RetrievedChunk], best first
Generate: question + RetrievedChunk list -> Answer
Display:  Answer.sources -> visible list of file / page / passage

Chunk IDs look like "{file}:p{page}:c{chunk_index}", for example
"regulations.pdf:p3:c2". They change when the chunk size changes, so
evaluation data refers to file and page, not to chunk IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PageRecord:
    """Text of one page (or one whole TXT/MD file) with its origin."""

    file: str
    page: int
    text: str
    file_hash: str


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    file: str
    page: int
    chunk_index: int
    text: str
    file_hash: str

    @staticmethod
    def make_id(file: str, page: int, chunk_index: int) -> str:
        return f"{file}:p{page}:c{chunk_index}"

    @classmethod
    def create(cls, file: str, page: int, chunk_index: int, text: str, file_hash: str) -> Chunk:
        return cls(
            id=cls.make_id(file, page, chunk_index),
            file=file,
            page=page,
            chunk_index=chunk_index,
            text=text,
            file_hash=file_hash,
        )

    def metadata(self) -> dict[str, str | int]:
        """Fields stored next to the vector in the vector store."""
        return {
            "file": self.file,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "file_hash": self.file_hash,
        }


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

    @property
    def source_label(self) -> str:
        return f"{self.chunk.file} p.{self.chunk.page}"


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    model: str = ""
    latency_ms: float = 0.0
    prompt_version: str = ""
