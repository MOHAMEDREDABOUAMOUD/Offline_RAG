import dataclasses

import pytest

from offline_rag.schemas import Answer, Chunk, PageRecord, RetrievedChunk


def make_chunk(**overrides):
    values = {
        "file": "regulations.pdf",
        "page": 3,
        "chunk_index": 2,
        "text": "The lab closes at 18:00.",
        "file_hash": "abc123",
    }
    values.update(overrides)
    return Chunk.create(**values)


def test_chunk_id_format():
    assert make_chunk().id == "regulations.pdf:p3:c2"
    assert Chunk.make_id("notes.md", 1, 0) == "notes.md:p1:c0"


def test_chunk_ids_are_deterministic_and_unique():
    assert make_chunk().id == make_chunk().id
    assert make_chunk(chunk_index=1).id != make_chunk(chunk_index=2).id
    assert make_chunk(page=1).id != make_chunk(page=2).id


def test_chunk_metadata_has_provenance_only():
    meta = make_chunk().metadata()
    assert meta == {"file": "regulations.pdf", "page": 3, "chunk_index": 2, "file_hash": "abc123"}
    assert all(isinstance(v, str | int) for v in meta.values())


def test_records_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_chunk().text = "changed"
    with pytest.raises(dataclasses.FrozenInstanceError):
        PageRecord("a.txt", 1, "x", "h").page = 2


def test_retrieved_chunk_source_label():
    hit = RetrievedChunk(chunk=make_chunk(), score=0.82, rank=1)
    assert hit.source_label == "regulations.pdf p.3"


def test_answer_defaults():
    answer = Answer(question="When does the lab close?", text="At 18:00.")
    assert answer.sources == []
    assert Answer(question="q", text="t").sources is not answer.sources
