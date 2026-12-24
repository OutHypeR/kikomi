"""Checks the Anthropic request shape and stream parsing against a local fake server."""
import asyncio
import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kikomi.llm import AnthropicLLM, OpenAICompatibleLLM, explain, with_time_limit

EVENTS = [
    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
        "model": "claude-opus-5", "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
    *[("content_block_delta", {"type": "content_block_delta", "index": 0,
        "delta": {"type": "thinking_delta", "thinking": ""}})] * 3,
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
        "delta": {"type": "signature_delta", "signature": "c2lnbmVk"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi Ana! "}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Good to hear you."}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 8}}),
    ("message_stop", {"type": "message_stop"}),
]


@pytest.fixture
def fake_api(monkeypatch):
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["beta"] = self.headers.get("anthropic-beta")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for name, data in EVENTS:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    yield seen
    server.shutdown()


@pytest.mark.parametrize("fallbacks", [True, False])
def test_stream_request_and_text(fake_api, fallbacks):
    llm = AnthropicLLM(model="claude-opus-5", effort="low", fallbacks=fallbacks)

    async def run():
        return [t async for t in llm.stream("You are Nova.", [{"role": "user", "content": "Ana: hi nova"}])]

    pieces = asyncio.run(run())
    assert [p for p in pieces if p] == ["Hi Ana! ", "Good to hear you."]
    assert pieces.index("Hi Ana! ") >= 5  # it shows signs of life while Claude is thinking
    body = fake_api["body"]
    assert body["model"] == "claude-opus-5" and body["stream"] is True
    assert body["output_config"] == {"effort": "low"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["messages"] == [{"role": "user", "content": "Ana: hi nova"}]
    if fallbacks:
        assert body["fallbacks"] == "default"
        assert "server-side-fallback-2026-07-01" in (fake_api["beta"] or "")
    else:
        assert "fallbacks" not in body


def test_time_limit_is_per_piece():
    closed = []

    async def reply(*waits):
        try:
            for seconds in waits:
                await asyncio.sleep(seconds)
                yield "word "
        finally:
            closed.append(True)

    async def run(*waits, limit=0.1):
        got = []
        try:
            async for piece in with_time_limit(reply(*waits), limit):
                got.append(piece)
        except asyncio.TimeoutError:
            got.append("gave up")
        return got

    assert asyncio.run(run(0.05, 0.05, 0.05)) == ["word "] * 3  # longer than the limit in total
    assert asyncio.run(run(0, 5)) == ["word ", "gave up"]
    assert asyncio.run(run(0.05, limit=0)) == ["word "]  # 0 = no limit
    assert len(closed) == 3  # the request is closed each time


@contextlib.contextmanager
def ai_service(status, error):
    """An AI service that answers everything with this error. Gives its address."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"type": "error", "error": error}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


async def why_it_failed(llm):
    llm.client = llm.client.with_options(max_retries=0)
    with pytest.raises(Exception) as caught:
        async for _ in llm.stream("You are Nova.", [{"role": "user", "content": "hi"}]):
            pass
    return explain(caught.value)


@pytest.mark.parametrize("status, kind, message, explained", [
    (401, "authentication_error", "invalid x-api-key", "the AI service didn't accept the API key"),
    (400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API.",
     "the AI account has run out of credit"),
    (400, "invalid_request_error", "You have reached your specified API usage limits.",
     "the AI account has reached its spending limit"),
    (403, "permission_error", "Your API key does not have permission", "the API key isn't allowed to use this AI model"),
    (404, "not_found_error", "model: claude-typo", "the AI service doesn't have the model it was asked for"),
    (429, "rate_limit_error", "Too many requests", "the AI service is getting too many requests right now"),
    (529, "overloaded_error", "Overloaded", "the AI service is having problems"),
    (400, "invalid_request_error", "account 1234 did something odd", "something went wrong with the AI"),
])
def test_errors_from_the_ai_service_are_explained(monkeypatch, status, kind, message, explained):
    with ai_service(status, {"type": kind, "message": message}) as address:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        assert asyncio.run(why_it_failed(AnthropicLLM())) == explained


@pytest.mark.parametrize("code, explained", [  # OpenAI uses the same status, 429, for both
    ("insufficient_quota", "the AI account has run out of credit"),
    ("rate_limit_exceeded", "the AI service is getting too many requests right now"),
])
def test_openai_out_of_credit_is_not_too_many_requests(code, explained):
    with ai_service(429, {"message": "Please try again later.", "type": code, "param": None, "code": code}) as address:
        assert asyncio.run(why_it_failed(OpenAICompatibleLLM("gpt", base_url=f"{address}/v1"))) == explained


def test_a_missing_key_and_an_unreachable_server_are_explained(monkeypatch, caplog):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, "no-such-folder")  # nor a key saved on this computer

    llm = AnthropicLLM()
    assert "ANTHROPIC_API_KEY is not set" in caplog.text
    assert asyncio.run(why_it_failed(llm)) == "no API key is set for the AI"
    ollama_off = OpenAICompatibleLLM("llama3.1:8b", base_url="http://127.0.0.1:9/v1")
    assert asyncio.run(why_it_failed(ollama_off)) == "the AI service can't be reached"
    assert explain(asyncio.TimeoutError()) == "the AI took too long to answer"


def test_a_model_that_is_thinking_shows_signs_of_life():
    from types import SimpleNamespace

    async def response():
        for text in ["<think>hmm", None, " so</think>", "Hi!"]:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    async def create(**kw):
        return response()

    llm = OpenAICompatibleLLM("qwen3")
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def run():
        return [piece async for piece in llm.stream("You are Nova.", [])]

    assert asyncio.run(run()) == ["", "", "", "Hi!"]
