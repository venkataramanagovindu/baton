# Baton

One app that remembers context across AI tools and passes a task from one model to the next.

So far it can send a question to Claude, and it can find the right parts of past chats to send along with it. The chats in this repository are made up.

## Set up on a Mac

1. Install [uv](https://docs.astral.sh/uv/), which manages Python and the packages: `brew install uv`
2. Get the code and create your private settings file:

   ```bash
   git clone https://github.com/venkataramanagovindu/baton.git
   cd baton
   cp .env.example .env
   ```

3. Create an API key in the [Claude Console](https://platform.claude.com/settings/keys). API use is billed separately from a Claude chat subscription.
4. Open `.env` (`open -e .env`), replace `paste-your-key-here` with your key and save.

This repository is public. Git ignores `.env`, so keep the key there and nowhere else.

## Run

```bash
uv run baton
uv run baton "What is RAG?"
```

The first run also downloads Python and the packages.

Then try the memory. It lives in a Postgres database that runs in [Docker Desktop](https://www.docker.com/products/docker-desktop/), so open that first:

```bash
docker compose up -d --wait
uv run baton-memory build
uv run baton-memory search "Which database did we pick, and why?"
uv run baton-memory ask "Which database did we pick, and why?"
```

`build` downloads a 65 MB embedding model the first time. `build` and `search` run on your machine and cost nothing. Only `ask` calls Claude.

`docker compose stop` stops the database and keeps the memory. `docker compose down --volumes` deletes the memory too.

## Test

```bash
uv run pytest
```

The tests use a fake Claude and a fake embedding model, so they need no key or model download and cost nothing. The search tests use the local database and are skipped when it is not running.

## How the call works

The code is in [`src/baton/first_call.py`](src/baton/first_call.py).

- **Messages:** a request carries a list of messages, each with a role (`user` or `assistant`) and its text.
- **System prompt:** instructions that set how Claude behaves, kept apart from the user's question.
- **Tokens:** models read and write text in small pieces called tokens. You pay per token, in and out, and Claude's thinking counts as output.
- **Stateless:** Claude remembers nothing between calls. Anything it should know has to be sent again in the request. Baton's shared memory fills this gap.

## How the memory works

The code is in [`src/baton/memory.py`](src/baton/memory.py), in this order.

- **Chunking:** each chat is cut into small pieces, here one question with its reply. A whole chat mixes several topics, and a lone message such as "OK, do that" means nothing.
- **Embedding:** a small model turns each chunk into 384 numbers that stand for its meaning. Texts with similar meanings get similar numbers, even when they share no words.
- **Vector search:** the question is turned into numbers the same way, and the chunks with the closest numbers win. "Closest" is measured by cosine similarity, which compares the direction of two lists of numbers.
- **RAG (retrieval-augmented generation):** the chunks found are placed in front of the question and sent to Claude. That step is `build_prompt` in [`src/baton/memory_cli.py`](src/baton/memory_cli.py).

Search always returns the closest chunks, even when nothing in memory fits. Ask `search "What is my dog called?"` to see it. That is why the system prompt tells Claude to say when the notes do not hold the answer.

### Inside Postgres

[pgvector](https://github.com/pgvector/pgvector) is an extension that lets Postgres store and compare embeddings. It adds two things that Baton uses:

- **A column type:** `vector(384)` holds one embedding, so each row keeps a chunk's text and its numbers together.
- **An operator:** `a <=> b` is the cosine distance between two vectors. Search is then ordinary SQL: `ORDER BY embedding <=> question LIMIT 3`.

To look at the table yourself:

```bash
docker compose exec db psql -U baton -c "SELECT id, title, left(embedding::text, 50) AS embedding FROM chunks"
```

There is no index on the embeddings yet. Postgres compares the question with every row, which is exact and quick at this size. A large memory would add an HNSW index, which is faster but can miss a close match now and then.
