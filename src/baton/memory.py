"""Baton's shared memory: save past chats, then find the parts that fit a question.

chats -> chunks -> embeddings -> Postgres        (build, done once)
question -> embedding -> closest rows            (search, done per question)
"""

import os
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).parents[2]
SAMPLE_CHATS = ROOT / "samples" / "chats.json"
LOCAL_DATABASE = "postgresql://baton:baton@localhost:5433/baton"  # Matches compose.yaml.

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


# --- 3. Storage ----------------------------------------------------------------

# vector(384) is the column type that pgvector adds to Postgres: a list of 384 numbers.
# Each row records its embedding model, because numbers from two different models
# cannot be compared with each other.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source          text NOT NULL,
    title           text NOT NULL,
    date            date NOT NULL,
    text            text NOT NULL,
    embedding_model text NOT NULL,
    embedding       vector(384) NOT NULL
)
"""


def connect() -> psycopg.Connection:
    """Open the database in DATABASE_URL, or the local one from compose.yaml."""
    url = os.environ.get("DATABASE_URL") or LOCAL_DATABASE
    conn = psycopg.connect(url, autocommit=True, connect_timeout=5)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")  # Turns pgvector on.
    register_vector(conn)  # Lets Python send and read vectors.
    conn.execute(CREATE_TABLE)
    return conn


def build(conn: psycopg.Connection, chats: list[dict], embed: Embedder) -> list[Chunk]:
    """Chunk and embed every chat, then replace what is in memory with the result."""
    chunks = [chunk for chat in chats for chunk in chunk_chat(chat)]
    # The title goes in too, so a chunk that never names its topic can still be found.
    vectors = embed([f"{chunk.title}\n{chunk.text}" for chunk in chunks])

    with conn.transaction(), conn.cursor() as cursor:
        cursor.execute("DELETE FROM chunks")
        cursor.executemany(
            """
            INSERT INTO chunks (source, title, date, text, embedding_model, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [
                (c.source, c.title, c.date, c.text, EMBEDDING_MODEL, v)
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
    return chunks


# --- 4. Vector search ----------------------------------------------------------

# <=> is pgvector's cosine distance: how far apart two vectors point. 0 means the
# same direction, so a very similar meaning. 1 minus the distance is the similarity.
#
# Postgres compares the question with every row here, which is exact and quick for
# thousands of chunks. With far more, an HNSW index finds the closest rows without
# checking them all, in exchange for missing one now and then.
SEARCH = """
SELECT 1 - (embedding <=> %(question)s) AS similarity, source, title, date::text, text
FROM chunks
WHERE embedding_model = %(model)s
ORDER BY embedding <=> %(question)s
LIMIT %(top_k)s
"""


def search(
    conn: psycopg.Connection, question: str, embed: Embedder, top_k: int = 3
) -> list[tuple[float, Chunk]]:
    """Return the `top_k` saved chunks closest in meaning to the question, best first."""
    vector = embed([question])[0]
    rows = conn.execute(SEARCH, {"question": vector, "model": EMBEDDING_MODEL, "top_k": top_k})
    return [(similarity, Chunk(*columns)) for similarity, *columns in rows]
