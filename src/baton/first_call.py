"""Baton's first call to Claude: send one question, print the reply.

Run it with:  uv run baton "your question"
"""

import os
import sys

import anthropic
from anthropic.types import Message
from dotenv import load_dotenv

MODEL = "claude-opus-5-6"

# The system prompt sets Claude's role. It is separate from the user's question.
SYSTEM = "You are a friendly teacher. Answer in three sentences or fewer, in plain words."

DEFAULT_QUESTION = "What is an embedding, in the sense used in AI search?"


def ask(client: anthropic.Anthropic, question: str, system: str = SYSTEM) -> Message:
    """Send one question to Claude and return the whole response.

    The API is stateless: Claude sees only what is in this request and remembers
    nothing from earlier calls. Baton's shared memory (memory.py) fills that gap
    by finding past notes to send along with the question.
    """
    return client.messages.create(
        model=MODEL,
        max_tokens=16000,  # A hard limit on output, including Claude's thinking.
        system=system,
        messages=[{"role": "user", "content": question}],
    )


def reply_text(response: Message) -> str:
    """Join the text parts of a response.

    `content` is a list because a response can also hold other kinds of block,
    such as Claude's thinking or a request to use a tool.
    """
    return "".join(block.text for block in response.content if block.type == "text")


def send_question(question: str, system: str = SYSTEM) -> Message:
    """Call Claude with the key from .env, or stop with a plain message if it fails."""
    load_dotenv()  # Copies ANTHROPIC_API_KEY from .env into the environment.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("No API key found. Copy .env.example to .env and put your key in it.")

    try:
        # The client finds the key in the environment, so it never appears in code.
        response = ask(anthropic.Anthropic(), question, system)
    except anthropic.AuthenticationError:
        sys.exit("Claude rejected the API key. Check ANTHROPIC_API_KEY in your .env file.")
    except anthropic.RateLimitError:
        sys.exit("Too many requests, or a usage limit was reached. Wait a minute and try again.")
    except anthropic.APIStatusError as error:
        sys.exit(f"Claude returned an error ({error.status_code}): {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach Claude. Check your internet connection.")

    if response.stop_reason == "refusal":
        sys.exit("Claude declined to answer this question.")
    return response


def print_reply(question: str, response: Message) -> None:
    print(f"You: {question}\n")
    print(f"Claude: {reply_text(response)}\n")
    if response.stop_reason == "max_tokens":
        print("(The reply was cut off because it reached max_tokens.)")
    usage = response.usage
    print(f"Tokens: {usage.input_tokens} in, {usage.output_tokens} out")


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    print_reply(question, send_question(question))


if __name__ == "__main__":
    main()
