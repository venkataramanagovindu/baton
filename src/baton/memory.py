"""Baton's shared memory: save past chats, then find the parts that fit a question.

    chats -> chunks -> embeddings -> saved file      (build, done once)
    question -> embedding -> closest chunks          (search, done per question)
"""

import json
import textwrap
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
SAMPLE_CHATS = ROOT / "samples" / "chats.json"
MEMORY_FILE = ROOT / "data" / "memory.json"  # Git ignores data/, so memory stays private.

# A small, free model that runs on your own machine. It cannot write text.
# All it does is turn text into 384 numbers.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# The model ignores text past 512 tokens. English averages about four characters
# per token, so this stays well under the limit.
MAX_CHUNK_CHARS = 1000


@dataclass
class Chunk:
    source: str
    title: str
    date: str
    text: str


# Takes a list of texts and returns one row of numbers per text.
Embedder = Callable[[list[str]], np.ndarray]


# --- 1. Chunking ---------------------------------------------------------------


def split_long(text: str, limit: int) -> list[str]:
    """Split text into pieces of at most `limit` characters, at paragraphs if possible."""
    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        if pieces and len(pieces[-1]) + 2 + len(paragraph) <= limit:
            pieces[-1] += "\n\n" + paragraph
        elif len(paragraph) <= limit:
            pieces.append(paragraph)
        else:
            pieces += textwrap.wrap(paragraph, limit)
    return pieces


def chunk_chat(chat: dict) -> list[Chunk]:
    """Cut one chat into chunks: each question together with its reply.

    A whole chat is too big, because one embedding would blur all its topics
    together. A single message is too small, because "OK, do that" means nothing
    alone. A question with its reply is usually one complete idea.
    """
    exchanges: list[str] = []
    for message in chat["messages"]:
        line = f"{message['role']}: {message['text']}"
        if message["role"] == "user" or not exchanges:
            exchanges.append(line)
        else:
            exchanges[-1] += "\n\n" + line

    return [
        Chunk(chat["source"], chat["title"], chat["date"], piece)
        for exchange in exchanges
        for piece in split_long(exchange, MAX_CHUNK_CHARS)
    ]


# --- 2. Embeddings -------------------------------------------------------------


def load_embedder() -> Embedder:
    """Load the embedding model. The first run downloads it, about 70 MB."""
    from fastembed import TextEmbedding  # Imported here because it is slow to load.

    model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(ROOT / ".cache" / "fastembed"))
    return lambda texts: np.array(list(model.embed(texts)))


def build(chats: list[dict], embed: Embedder, path: Path = MEMORY_FILE) -> list[Chunk]:
    """Chunk and embed every chat, then save text and numbers side by side."""
    chunks = [chunk for chat in chats for chunk in chunk_chat(chat)]
    # The title goes in too, so a chunk that never names its topic can still be found.
    vectors = embed([f"{chunk.title}\n{chunk.text}" for chunk in chunks])

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(c) | {"embedding": v.tolist()} for c, v in zip(chunks, vectors, strict=True)]
    path.write_text(json.dumps({"model": EMBEDDING_MODEL, "chunks": rows}))
    return chunks


# --- 3. Vector search ----------------------------------------------------------


def similarity(question: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity: how closely each vector points the same way as the question.

    1 means the same direction, so a very similar meaning. Lower means less alike.
    """
    lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(question)
    return vectors @ question / lengths


def search(
    question: str, embed: Embedder, path: Path = MEMORY_FILE, top_k: int = 3
) -> list[tuple[float, Chunk]]:
    """Return the `top_k` saved chunks closest in meaning to the question, best first."""
    memory = json.loads(path.read_text())
    # Numbers from two different models cannot be compared with each other.
    if memory["model"] != EMBEDDING_MODEL:
        raise ValueError("Memory was built with another embedding model. Build it again.")

    vectors = np.array([row.pop("embedding") for row in memory["chunks"]])
    scores = similarity(embed([question])[0], vectors)
    best = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), Chunk(**memory["chunks"][i])) for i in best]
