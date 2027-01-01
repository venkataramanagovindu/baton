"""Tests that use a fake embedding model, so they need no download."""

import numpy as np

from baton import memory
from baton.memory_cli import build_prompt

TOPICS = [("database", "postgres"), ("bread", "sourdough"), ("holiday", "lisbon")]


def fake_embed(texts: list[str]) -> np.ndarray:
    """One number per topic. A real model learns such directions from lots of text."""
    return np.array(
        [[0.01 + sum(word in text.lower() for word in topic) for topic in TOPICS] for text in texts]
    )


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


def test_search_finds_meaning_without_shared_words(tmp_path):
    path = tmp_path / "memory.json"
    chats = [chat("Baking", "My sourdough is flat"), chat("Storage", "Postgres it is")]
    memory.build(chats, fake_embed, path)

    results = memory.search("Which database?", fake_embed, path, top_k=1)

    assert [chunk.title for _, chunk in results] == ["Storage"]


def test_prompt_holds_notes_and_question():
    chunk = memory.Chunk("ChatGPT", "Storage", "2026-01-01", "Postgres it is")

    prompt = build_prompt("Which database?", [chunk])

    assert "ChatGPT chat: Storage" in prompt
    assert "Postgres it is" in prompt
    assert prompt.endswith("Question: Which database?")
