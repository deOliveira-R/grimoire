"""A small client for E0: structured chat calls to GPT and Grok through the site gateway.

E0 writes and grades questions with three model families (D57). Claude runs as
Claude Code sub-agents; GPT and Grok are called here, through the site's LiteLLM
gateway in OpenAI format, asking for JSON that matches a schema.

This is an E0 tool, not the production LLM port. C3 (`src/grimoire/llm/`, L1-L4)
will replace it with tasks, adapters and the `llm_calls` log; this keeps to the
same habits so nothing has to be unlearned: one repair retry for invalid output,
backoff on 429/5xx, no retry on 4xx.

The gateway's URL and the model IDs are site facts. The defaults below are the
generic family names; a site passes its own via `models=` or the environment.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

# Generic family -> model id. Site deployments override with GRIMOIRE_EVAL_MODEL_<FAMILY>.
FAMILIES = {
    "gpt": os.environ.get("GRIMOIRE_EVAL_MODEL_GPT", "gpt-5-6-sol"),
    "grok": os.environ.get("GRIMOIRE_EVAL_MODEL_GROK", "grok-4-6"),
    "claude": os.environ.get("GRIMOIRE_EVAL_MODEL_CLAUDE", "claude-opus-5-5"),
}
TRANSIENT = {408, 429, 500, 502, 503, 504}
# Network failures are transient too: a connection reset killed the first full E0 run.
NETWORK_ERRORS = (ConnectionError, TimeoutError, urllib.error.URLError, OSError)


class GatewayError(Exception):
    pass


def _http(url: str, body: bytes, headers: dict, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _valid(obj, schema: dict) -> bool:
    from jsonschema import Draft202012Validator

    return Draft202012Validator(schema).is_valid(obj)


def chat_json(
    family: str,
    system: str,
    user: str,
    schema: dict,
    *,
    base_url: str,
    key: str,
    model: str | None = None,
    max_tokens: int = 4000,
    temperature: float | None = None,
    timeout: float = 180.0,
    attempts: int = 4,
    repairs: int = 1,
    backoff: float = 5.0,
    transport=_http,
    on_invalid=None,
) -> dict:
    """One chat call that must return JSON matching `schema`. Raises GatewayError.

    `repairs` is how many times an invalid output is retried (one, as C3 will do; Grok
    fails intermittently and gets more). `on_invalid(content)` is called with every
    rejected output, so failures can be logged instead of lost.
    """
    model = model or FAMILIES[family]
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema, "strict": True},
        },
    }
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = base_url.rstrip("/") + "/chat/completions"

    repaired = 0
    last_network_error = None
    for attempt in range(attempts + repairs):
        try:
            status, raw = transport(url, json.dumps(body).encode(), headers, timeout)
        except NETWORK_ERRORS as e:
            last_network_error = e
            time.sleep(backoff * (attempt + 1))
            continue
        if status in TRANSIENT:
            time.sleep(backoff * (attempt + 1))
            continue
        if status != 200:
            raise GatewayError(f"{family}/{model}: HTTP {status}: {raw[:300]!r}")
        content = json.loads(raw)["choices"][0]["message"].get("content") or ""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None and _valid(parsed, schema):
            return parsed
        if on_invalid is not None:
            on_invalid(content)
        if repaired >= repairs:
            raise GatewayError(f"{family}/{model}: output failed the schema {repaired + 1} times")
        repaired += 1
    if last_network_error is not None:
        raise GatewayError(f"{family}/{model}: network error: {last_network_error!r}")
    raise GatewayError(f"{family}/{model}: gave up after {attempts} attempts")
