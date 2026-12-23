"""Each batch sender speaks its provider's format, checked without a network."""

import json
from types import SimpleNamespace

import httpx
import pytest

from src.models import batching
from src.models.alibaba import wrapper as alibaba_wrapper
from src.models.anthropic import wrapper as anthropic_wrapper
from src.models.google import wrapper as google_wrapper
from src.models.inference_controls import recorded_inference_controls
from src.models.openai import wrapper as openai_wrapper
from src.models.registry import get_model_interface
from src.models.xai import wrapper as xai_wrapper

REQUESTS = [
    batching.BatchRequest("econbench-1-0001-00001", "Première question", 64, 0.5),
    batching.BatchRequest("econbench-1-0001-00002", "Second question", 64, 0.5),
]
FIRST, SECOND = (request.custom_id for request in REQUESTS)


def lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def chat(text, model):
    return {
        "model": model,
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3},
    }


class Server:
    """Answer SDK requests from a table and keep what was sent."""

    def __init__(self, routes):
        self.routes = routes
        self.sent = {}

    def __call__(self, request):
        key = f"{request.method} {request.url.path}"
        self.sent[key] = request
        answer = self.routes[key]
        if callable(answer):
            answer = answer(request)
        if isinstance(answer, str):
            return httpx.Response(200, text=answer)
        return httpx.Response(200, json=answer)

    def uploaded_rows(self, path):
        body = self.sent[f"POST {path}"].content.decode("utf-8")
        return [json.loads(row) for row in body.splitlines() if row.startswith("{")]


def openai_style(monkeypatch, module, model_id, routes, base_url):
    monkeypatch.setenv(module.LLMInterface.api_key_variable, "test-key")
    interface = module.LLMInterface(model_id)
    assert str(interface.client.base_url).rstrip("/") == base_url
    server = Server(routes)
    interface.client = interface.client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(server))
    )
    return interface, server


def openai_batch(status, **fields):
    return {
        "id": "batch_1", "object": "batch", "status": status, "created_at": 1,
        "completion_window": "24h", "endpoint": "/v1/chat/completions",
        "input_file_id": "file-in", **fields,
    }


@pytest.mark.parametrize("module, provider, model_id, base_url, prefix, label_key", [
    (openai_wrapper, "openai", "gpt-5.2-2025-12-11", "https://api.openai.com/v1",
     "/v1", "econbench_label"),
    (alibaba_wrapper, "alibaba", "qwen3.8-max", alibaba_wrapper.SINGAPORE_BASE_URL,
     "/compatible-mode/v1", "ds_name"),
])
def test_openai_format(
    monkeypatch, module, provider, model_id, base_url, prefix, label_key
):
    finished = openai_batch(
        "expired", output_file_id="out", error_file_id="err",
        metadata={label_key: "label-1"},
    )
    interface, server = openai_style(monkeypatch, module, model_id, {
        f"POST {prefix}/files": {"id": "file-in"},
        f"POST {prefix}/batches": openai_batch("validating"),
        f"GET {prefix}/batches": {"object": "list", "data": [finished], "has_more": False},
        f"GET {prefix}/batches/batch_1": finished,
        f"GET {prefix}/files/out/content": lines([{
            "custom_id": FIRST, "error": None,
            "response": {"status_code": 200, "body": chat(" CHOICE=A\u2028", model_id)},
        }]),
        f"GET {prefix}/files/err/content": lines([{
            "custom_id": SECOND, "response": None,
            "error": {"code": "batch_expired", "message": "too late"},
        }]),
    }, base_url)
    sender = batching.create_batch_sender(provider, interface)

    assert sender.submit("label-1", REQUESTS) == "batch_1"
    rows = server.uploaded_rows(f"{prefix}/files")
    live = interface.build_request("Première question", 64, 0.5)
    live.update(live.pop("extra_body", {}))
    assert rows[0] == {
        "custom_id": FIRST, "method": "POST", "url": "/v1/chat/completions",
        "body": live,
    }
    if provider == "alibaba":
        assert rows[0]["body"]["enable_thinking"] is False
    created = json.loads(server.sent[f"POST {prefix}/batches"].content)
    assert created["metadata"] == {label_key: "label-1"}
    assert created["completion_window"] == "24h"

    assert sender.find("label-1") == "batch_1"
    assert sender.find("label-2") is None
    assert sender.ended("batch_1")
    answers, missing = sender.collect("batch_1")
    assert answers[0] == batching.BatchAnswer(FIRST, " CHOICE=A\u2028", 9, 3, served_model=model_id)
    assert answers[1].error["retryable"] is True
    assert missing["retryable"] is True


def test_openai_responses_models_and_a_failed_file(monkeypatch):
    failed = openai_batch("failed", errors={"object": "list", "data": [
        {"code": "token_limit_exceeded", "message": "queue is full"}
    ]})
    interface, _ = openai_style(
        monkeypatch, openai_wrapper, "gpt-5.2-pro-2025-12-11",
        {"GET /v1/batches/batch_1": failed}, "https://api.openai.com/v1",
    )
    sender = batching.create_batch_sender("openai", interface)
    assert sender.endpoint == "/v1/responses"
    answers, missing = sender.collect("batch_1")
    assert answers == []
    assert missing["retryable"] is False
    assert missing["message"] == "queue is full"
    row = {"custom_id": FIRST, "response": {"status_code": 200, "body": {
        "model": "gpt-5.2-pro-2025-12-11",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "OFFER=5"}]},
        ],
        "usage": {"input_tokens": 9, "output_tokens": 3},
    }}}
    assert sender._answer(row, batching._responses_answer) == batching.BatchAnswer(
        FIRST, "OFFER=5", 9, 3, served_model="gpt-5.2-pro-2025-12-11"
    )


def test_xai_format(monkeypatch):
    def results(request):
        if request.url.params.get("pagination_token") == "next":
            return {"results": [{
                "batch_request_id": SECOND,
                "batch_result": {"error": "overloaded", "response": None},
            }], "pagination_token": None}
        return {"results": [{
            "batch_request_id": FIRST,
            "batch_result": {
                "error": "", "response": {"chat_get_completion": chat("CHOICE=B", "grok-4.7")},
            },
        }], "pagination_token": "next"}

    state = {
        "num_requests": 0, "num_pending": 0, "num_success": 0,
        "num_error": 0, "num_cancelled": 0,
    }
    batch = {"batch_id": "b1", "name": "label-1", "state": state}
    interface, server = openai_style(monkeypatch, xai_wrapper, "grok-4.7", {
        "POST /v1/files": {"id": "file-in"},
        "POST /v1/batches": batch,
        "GET /v1/batches": {"batches": [batch], "pagination_token": None},
        "GET /v1/batches/b1": batch,
        "GET /v1/batches/b1/results": results,
    }, "https://api.x.ai/v1")
    sender = batching.create_batch_sender("xai", interface)

    assert sender.submit("label-1", REQUESTS) == "b1"
    assert server.uploaded_rows("/v1/files")[1]["body"] == {
        "model": "grok-4.7",
        "messages": [{"role": "user", "content": "Second question"}],
        "max_completion_tokens": 64, "temperature": 0.5, "reasoning_effort": "low",
    }
    assert json.loads(server.sent["POST /v1/batches"].content) == {
        "name": "label-1", "input_file_id": "file-in",
    }
    assert sender.find("label-1") == "b1"
    assert not sender.ended("b1"), "the file has not been read yet"
    state.update(num_requests=2, num_success=1, num_error=1)
    assert sender.ended("b1")
    answers, _ = sender.collect("b1")
    assert answers[0] == batching.BatchAnswer(FIRST, "CHOICE=B", 9, 3, served_model="grok-4.7")
    assert answers[1].error["message"] == "overloaded"
    batch.update(cancel_time="now", cancel_by_xai_message="line 2 is invalid")
    assert sender.collect("b1")[1] == {
        "type": "batch_cancelled", "message": "line 2 is invalid", "retryable": False,
    }


def test_anthropic_format(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    interface = anthropic_wrapper.LLMInterface("claude-opus-4-7")
    batch = {
        "id": "msgbatch_1", "type": "message_batch", "processing_status": "ended",
        "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results",
    }
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-4-7",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": "CHOICE=A"},
        ],
        "usage": {"input_tokens": 9, "output_tokens": 3},
    }
    server = Server({
        "POST /v1/messages/batches": {**batch, "processing_status": "in_progress"},
        "GET /v1/messages/batches/msgbatch_1": batch,
        "GET /v1/messages/batches/msgbatch_1/results": lines([
            {"custom_id": "a", "result": {"type": "succeeded", "message": message}},
            {"custom_id": "b", "result": {"type": "errored", "error": {
                "type": "error",
                "error": {"type": "overloaded_error", "message": "busy"}}}},
            {"custom_id": "c", "result": {"type": "errored", "error": {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "bad"}}}},
            {"custom_id": "d", "result": {"type": "expired"}},
            {"custom_id": "e", "result": {"type": "canceled"}},
        ]),
    })
    interface.client = interface.client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(server))
    )
    sender = batching.create_batch_sender("anthropic", interface)
    assert sender.submit("label-1", REQUESTS) == "msgbatch_1"
    sent = json.loads(server.sent["POST /v1/messages/batches"].content)["requests"]
    assert sent[0] == {
        "custom_id": FIRST,
        "params": interface.build_request("Première question", 64, 0.5),
    }
    assert sender.ended("msgbatch_1")
    answers = {item.custom_id: item for item in sender.collect("msgbatch_1")[0]}
    assert answers["a"] == batching.BatchAnswer(
        "a", "CHOICE=A", 9, 3, served_model="claude-opus-4-7"
    )
    assert [answers[key].error["retryable"] for key in "bcde"] == [
        True, False, True, False
    ]
    with pytest.raises(batching.BatchLookupUnsupported):
        sender.find("label-1")


def test_google_format(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    interface = google_wrapper.LLMInterface("gemini-2.5-flash-lite")
    uploads = []
    job = SimpleNamespace(
        name="batches/1", display_name="label-1", error=None,
        state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
        dest=SimpleNamespace(file_name="files/out"),
    )
    created = {}
    output = lines([
        {"key": FIRST, "response": {
            "candidates": [{"content": {"parts": [
                {"text": "hidden", "thought": True}, {"text": "CHOICE=A"},
            ]}}],
            "modelVersion": "gemini-2.5-flash-lite",
            "usageMetadata": {
                "promptTokenCount": 9, "candidatesTokenCount": 2,
                "thoughtsTokenCount": 1,
            },
        }},
        {"key": SECOND, "error": {"code": 14, "message": "unavailable"}},
    ])
    live_bodies = []
    interface.client = google_wrapper.genai.Client(
        api_key="test-key",
        http_options={"httpx_client": httpx.Client(transport=httpx.MockTransport(
            lambda request: live_bodies.append(json.loads(request.content))
            or httpx.Response(200, json={
                "candidates": [], "modelVersion": "gemini-2.5-flash-lite",
            })
        ))},
    )
    interface.generate_response("Première question", 64, 0.5)
    interface.client = SimpleNamespace(
        files=SimpleNamespace(
            upload=lambda file, config: (
                uploads.append((file.read(), config)) or SimpleNamespace(name="files/in")
            ),
            download=lambda file: output.encode(),
        ),
        batches=SimpleNamespace(
            create=lambda **kwargs: created.update(kwargs) or job,
            get=lambda name: job, list=lambda config: [job],
        ),
    )
    sender = batching.create_batch_sender("google", interface)
    assert sender.submit("label-1", REQUESTS) == "batches/1"
    assert created == {
        "model": "gemini-2.5-flash-lite", "src": "files/in",
        "config": {"display_name": "label-1"},
    }
    row = json.loads(uploads[0][0].decode("utf-8").splitlines()[0])
    assert row["key"] == FIRST
    # The batch line is built by hand, so compare it with a real live request.
    # The client library leaves this one name in snake case, which the API also
    # accepts.
    thinking = live_bodies[0]["generationConfig"]["thinkingConfig"]
    thinking["thinkingBudget"] = thinking.pop("thinking_budget")
    assert row["request"] == live_bodies[0]
    assert sender.find("label-1") == "batches/1"
    answers, _ = sender.collect("batches/1")
    assert answers[0] == batching.BatchAnswer(
        FIRST, "CHOICE=A", 9, 3, served_model="gemini-2.5-flash-lite"
    )
    assert answers[1].error["retryable"] is True
    job.dest, job.state.name = None, "JOB_STATE_EXPIRED"
    assert sender.collect("batches/1") == ([], {
        "type": "batch_expired", "retryable": True,
        "message": "Batch batches/1 expired without this answer",
    })


def test_new_providers_never_receive_the_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    for variable, model_id in (
        ("XAI_API_KEY", "grok-4.7"), ("DASHSCOPE_API_KEY", "qwen3.8-max"),
    ):
        monkeypatch.delenv(variable, raising=False)
        with pytest.raises(RuntimeError, match=variable):
            get_model_interface(model_id)


def test_new_provider_reasoning_settings_are_recorded():
    grok = recorded_inference_controls("xai", "grok-4.7")
    assert grok["effective_reasoning_mode"] == "low"
    qwen = recorded_inference_controls("alibaba", "qwen3.8-max")
    assert qwen["provider_options"]["enable_thinking"] is False
    assert recorded_inference_controls("alibaba", "qwen-max")[
        "effective_reasoning_mode"
    ] == "not_supported"
    with pytest.raises(ValueError, match="no pinned"):
        recorded_inference_controls("xai", "grok-unknown")
