"""Tests that use a fake Claude, so they need no API key and cost nothing."""

import json

import anthropic
import httpx2

from baton.first_call import MODEL, ask, reply_text


def test_ask_sends_question_and_reads_reply():
    sent = {}

    def fake_claude(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "test"},
                    {"type": "text", "text": "Hello from Claude"},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake_claude)),
    )

    response = ask(client, "Hi")

    assert sent["model"] == MODEL
    assert sent["messages"] == [{"role": "user", "content": "Hi"}]
    assert reply_text(response) == "Hello from Claude"
