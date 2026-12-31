# Baton

One app that remembers context across AI tools and passes a task from one model to the next.

So far it does one thing: it sends a question to Claude and prints the reply.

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

## Test

```bash
uv run pytest
```

The tests use a fake Claude, so they need no key and cost nothing.

## How the call works

The code is in [`src/baton/first_call.py`](src/baton/first_call.py).

- **Messages:** a request carries a list of messages, each with a role (`user` or `assistant`) and its text.
- **System prompt:** instructions that set how Claude behaves, kept apart from the user's question.
- **Tokens:** models read and write text in small pieces called tokens. You pay per token, in and out, and Claude's thinking counts as output.
- **Stateless:** Claude remembers nothing between calls. Anything it should know has to be sent again in the request. This is the gap that Baton's shared memory will fill.
