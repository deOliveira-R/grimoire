"""E0 gateway client: JSON-schema chat calls to GPT and Grok through an OpenAI-format gateway."""

from __future__ import annotations

import json

import pytest

from grimoire.eval.gateway import FAMILIES, GatewayError, chat_json


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, body, headers, timeout):
        self.calls.append(json.loads(body))
        status, payload = self.responses.pop(0)
        return status, json.dumps(payload).encode()


SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
    "additionalProperties": False,
}


def ok(content):
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def test_returns_parsed_json_and_sends_the_schema():
    t = FakeTransport([ok('{"questions": ["a", "b"]}')])
    out = chat_json("gpt", "sys", "user", SCHEMA, base_url="https://g", key="k", transport=t)
    assert out == {"questions": ["a", "b"]}
    sent = t.calls[0]
    assert sent["model"] == FAMILIES["gpt"]
    assert sent["response_format"]["json_schema"]["schema"] == SCHEMA
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_retries_once_on_invalid_json_then_succeeds():
    t = FakeTransport([ok("not json"), ok('{"questions": []}')])
    out = chat_json("grok", "s", "u", SCHEMA, base_url="https://g", key="k", transport=t)
    assert out == {"questions": []}
    assert len(t.calls) == 2


def test_schema_violation_counts_as_invalid():
    t = FakeTransport([ok('{"wrong": 1}'), ok('{"also": "wrong"}')])
    with pytest.raises(GatewayError, match="schema"):
        chat_json("gpt", "s", "u", SCHEMA, base_url="https://g", key="k", transport=t)


def test_invalid_outputs_are_reported_not_lost():
    seen = []
    t = FakeTransport([ok("garbage 1"), ok("garbage 2"), ok('{"questions": ["y"]}')])
    out = chat_json(
        "grok",
        "s",
        "u",
        SCHEMA,
        base_url="https://g",
        key="k",
        transport=t,
        repairs=3,
        on_invalid=seen.append,
    )
    assert out == {"questions": ["y"]}
    assert seen == ["garbage 1", "garbage 2"]


def test_retries_transient_http_errors():
    t = FakeTransport([(429, {"error": "slow down"}), (503, {}), ok('{"questions": ["x"]}')])
    out = chat_json("gpt", "s", "u", SCHEMA, base_url="https://g", key="k", transport=t, backoff=0)
    assert out == {"questions": ["x"]}


def test_retries_network_errors_like_transient_statuses():
    """A connection reset killed the first full run: network errors must be retried."""
    calls = []

    def flaky(url, body, headers, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionResetError(104, "Connection reset by peer")
        if len(calls) == 2:
            raise TimeoutError("timed out")
        return 200, json.dumps(
            {"choices": [{"message": {"content": '{"questions": []}'}, "finish_reason": "stop"}]}
        ).encode()

    out = chat_json(
        "gpt", "s", "u", SCHEMA, base_url="https://g", key="k", transport=flaky, backoff=0
    )
    assert out == {"questions": []}
    assert len(calls) == 3


def test_gives_up_on_persistent_network_errors():
    def down(url, body, headers, timeout):
        raise ConnectionResetError(104, "reset")

    with pytest.raises(GatewayError, match="network"):
        chat_json("gpt", "s", "u", SCHEMA, base_url="https://g", key="k", transport=down, backoff=0)


def test_does_not_retry_auth_errors():
    t = FakeTransport([(403, {"error": "model not available"})])
    with pytest.raises(GatewayError, match="403"):
        chat_json("gpt", "s", "u", SCHEMA, base_url="https://g", key="k", transport=t, backoff=0)
    assert len(t.calls) == 1


def test_unknown_family_is_rejected():
    with pytest.raises(KeyError):
        chat_json("fable", "s", "u", SCHEMA, base_url="https://g", key="k")
