"""Tests that use a fake embedding model, so they need no download.

The search tests need the local database. They are skipped when it is not running.
"""

import numpy as np
import psycopg
import pytest

from baton import memory
from baton.memory_cli import build_prompt

TOPICS = [("database", "postgres"), ("bread", "sourdough"), ("holiday", "lisbon")]


@pytest.fixture
def conn(monkeypatch):
    """A connection that undoes everything at the end, so your own memory is left alone."""
    monkeypatch.delenv("DATABASE_URL", raising=False)  # Never test on a hosted database.
    try:
        conn = memory.connect()
    except psycopg.OperationalError:
        pytest.skip("The database is not running. Start it with: docker compose up -d --wait")
    with conn, conn.transaction(force_rollback=True):
        yield conn


def fake_embed(texts: list[str]) -> np.ndarray:
    """One number per topic, then zeros. A real model learns its 384 from lots of text."""
    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    for row, text in zip(vectors, texts):
        for column, topic in enumerate(TOPICS):
            row[column] = 0.01 + sum(word in text.lower() for word in topic)
    return vectors


def chat(title: str, *texts: str) -> dict:
    roles = ["user", "assistant"] * len(texts)
    messages = [{"role": r, "text": t} for r, t in zip(roles, texts)]
    return {"source": "Claude", "title": title, "date": "2026-01-01", "messages": messages}


def test_each_question_stays_with_its_reply():
    chunks = memory.chunk_chat(chat("T", "Q1", "A1", "Q2", "A2"))

    assert [c.text for c in chunks] == ["user: Q1\n\nassistant: A1", "user: Q2\n\nassistant: A2"]


def test_long_replies_are_split_without_losing_words():
    reply = "\n\n".join(["short", "word " * 500, "end"])

    chunks = memory.chunk_chat(chat("T", "Q", reply))

    assert len(chunks) > 1
    assert all(len(c.text) <= memory.MAX_CHUNK_CHARS for c in chunks)
    assert " ".join(c.text for c in chunks).split() == f"user: Q assistant: {reply}".split()


def test_search_finds_meaning_without_shared_words(conn):
    chats = [chat("Baking", "My sourdough is flat"), chat("Storage", "Postgres it is")]
    memory.build(conn, chats, fake_embed)

    results = memory.search(conn, "Which database?", fake_embed, top_k=1)

    assert [chunk.title for _, chunk in results] == ["Storage"]


def test_building_again_replaces_the_old_memory(conn):
    memory.build(conn, [chat("Old", "Lisbon")], fake_embed)
    memory.build(conn, [chat("New", "Lisbon")], fake_embed)

    results = memory.search(conn, "holiday", fake_embed)

    assert [chunk.title for _, chunk in results] == ["New"]


def test_search_skips_chunks_from_another_embedding_model(conn):
    memory.build(conn, [chat("Trip", "Lisbon")], fake_embed)
    conn.execute("UPDATE chunks SET embedding_model = 'another-model'")

    assert memory.search(conn, "holiday", fake_embed) == []


def test_prompt_holds_notes_and_question():
    chunk = memory.Chunk("ChatGPT", "Storage", "2026-01-01", "Postgres it is")

    prompt = build_prompt("Which database?", [chunk])

    assert "ChatGPT chat: Storage" in prompt
    assert "Postgres it is" in prompt
    assert prompt.endswith("Question: Which database?")
