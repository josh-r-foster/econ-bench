"""Provider batch endpoints behind one submit, poll, and collect interface.

Every sender builds request bodies with the live wrapper for its provider, so a
batched question is sent with exactly the parameters a live call would use.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, replace
from typing import Any, Iterable, Iterator

from src.models.google.wrapper import output_tokens
from src.models.served_model import ModelMismatchError, confirm_served_model

RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class BatchRequest:
    custom_id: str
    prompt: str
    max_new_tokens: int
    temperature: float


@dataclass(frozen=True)
class BatchAnswer:
    """One response, or one failure when ``error`` is set."""

    custom_id: str
    response: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: dict[str, Any] | None = None
    served_model: str | None = None


class BatchLookupUnsupported(RuntimeError):
    """The provider cannot say whether an unconfirmed batch was created."""


def failure(
    custom_id: str, kind: str, message: str, *, retryable: bool
) -> BatchAnswer:
    return BatchAnswer(custom_id, error={
        "type": kind, "message": message or kind, "retryable": retryable,
    })


def _jsonl(rows: Iterable[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")


def _rows(text: str) -> Iterator[dict[str, Any]]:
    # Split on newlines only: answers may contain other Unicode line breaks.
    for line in text.split("\n"):
        if line.strip():
            yield json.loads(line)


def _chat_answer(custom_id: str, body: dict[str, Any]) -> BatchAnswer:
    usage = body.get("usage") or {}
    choices = body.get("choices") or [{}]
    return BatchAnswer(
        custom_id,
        response=(choices[0].get("message") or {}).get("content") or "",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        served_model=body.get("model"),
    )


def _responses_answer(custom_id: str, body: dict[str, Any]) -> BatchAnswer:
    usage = body.get("usage") or {}
    text = "".join(
        part.get("text") or ""
        for item in body.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    )
    return BatchAnswer(
        custom_id, response=text,
        prompt_tokens=usage.get("input_tokens"),
        completion_tokens=usage.get("output_tokens"),
        served_model=body.get("model"),
    )


class BatchSender:
    """Submit one batch, report when it has ended, and return its answers."""

    def __init__(self, interface: Any):
        self.interface = interface
        self.client = interface.client

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        """Create a batch named ``label`` and return the provider's batch ID."""
        raise NotImplementedError

    def find(self, label: str) -> str | None:
        """Return the ID of the batch named ``label``, or None if none exists."""
        raise NotImplementedError

    def ended(self, batch_id: str) -> bool:
        raise NotImplementedError

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        """Return the answers and the error that applies to any missing one."""
        raise NotImplementedError

    def collect_confirmed(
        self, batch_id: str
    ) -> tuple[list[BatchAnswer], dict[str, Any]]:
        """Collect a batch and reject answers from any other model."""
        answers, missing_error = self.collect(batch_id)
        return [self._confirmed(answer) for answer in answers], missing_error

    def _confirmed(self, answer: BatchAnswer) -> BatchAnswer:
        if answer.error is not None:
            return answer
        try:
            confirm_served_model(self.interface.model_id, answer.served_model)
        except ModelMismatchError as error:
            # The tokens stay on the failure because the provider charges for them.
            return replace(
                failure(
                    answer.custom_id, type(error).__name__, str(error), retryable=False
                ),
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
            )
        return answer


class OpenAIBatchSender(BatchSender):
    """OpenAI, and Alibaba through its OpenAI-compatible endpoint."""

    label_key = "econbench_label"

    @property
    def endpoint(self) -> str:
        return (
            "/v1/responses" if self.interface._api_mode == "responses"
            else "/v1/chat/completions"
        )

    def _upload(self, label: str, requests: list[BatchRequest]) -> str:
        rows = []
        for request in requests:
            body = self.interface.build_request(
                request.prompt, request.max_new_tokens, request.temperature
            )
            body.update(body.pop("extra_body", {}))
            rows.append({
                "custom_id": request.custom_id, "method": "POST",
                "url": self.endpoint, "body": body,
            })
        uploaded = self.client.files.create(
            file=(f"{label}.jsonl", _jsonl(rows)), purpose="batch"
        )
        return uploaded.id

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        return self.client.batches.create(
            input_file_id=self._upload(label, requests),
            endpoint=self.endpoint, completion_window="24h",
            metadata={self.label_key: label},
        ).id

    def find(self, label: str) -> str | None:
        for batch in self.client.batches.list(limit=100):
            if (batch.metadata or {}).get(self.label_key) == label:
                return batch.id
        return None

    def ended(self, batch_id: str) -> bool:
        return self.client.batches.retrieve(batch_id).status in {
            "completed", "failed", "expired", "cancelled"
        }

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        batch = self.client.batches.retrieve(batch_id)
        read = _responses_answer if self.endpoint == "/v1/responses" else _chat_answer
        answers = []
        for file_id in (batch.output_file_id, batch.error_file_id):
            if not file_id:
                continue
            for row in _rows(self.client.files.content(file_id).text):
                answers.append(self._answer(row, read))
        details = "; ".join(
            str(getattr(item, "message", item))
            for item in getattr(batch.errors, "data", None) or []
        )
        return answers, {
            "type": f"batch_{batch.status}",
            "message": details or f"Batch {batch_id} {batch.status} without this answer",
            "retryable": batch.status in {"completed", "expired"},
        }

    @staticmethod
    def _answer(row: dict[str, Any], read) -> BatchAnswer:
        custom_id = row["custom_id"]
        response = row.get("response") or {}
        status = response.get("status_code")
        body = response.get("body") or {}
        if status == 200 and not row.get("error"):
            return read(custom_id, body)
        error = row.get("error") or body.get("error") or {}
        code = str(error.get("code") or error.get("type") or f"http_{status}")
        return failure(
            custom_id, code, str(error.get("message") or ""),
            retryable=code == "batch_expired" or status in RETRYABLE_STATUS_CODES,
        )


class AlibabaBatchSender(OpenAIBatchSender):
    # The task name shown in the Model Studio console.
    label_key = "ds_name"


class XAIBatchSender(OpenAIBatchSender):
    """xAI accepts OpenAI-style files but has its own batch objects."""

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        params = {key: value for key, value in params.items() if value}
        return self.client.get(path, cast_to=object, options={"params": params})

    def _pages(self, path: str, key: str, limit: int) -> Iterator[dict[str, Any]]:
        token = None
        while True:
            page = self._get(path, limit=limit, pagination_token=token)
            yield from page.get(key) or []
            token = page.get("pagination_token")
            if not token:
                return

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        created = self.client.post("/batches", cast_to=object, body={
            "name": label, "input_file_id": self._upload(label, requests),
        })
        return created["batch_id"]

    def find(self, label: str) -> str | None:
        for batch in self._pages("/batches", "batches", 100):
            if batch.get("name") == label:
                return batch["batch_id"]
        return None

    def ended(self, batch_id: str) -> bool:
        batch = self._get(f"/batches/{batch_id}")
        state = batch["state"]
        # A new batch reports no requests until its file has been read.
        return bool(batch.get("cancel_time")) or (
            state["num_requests"] > 0 and state["num_pending"] == 0
        )

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        batch = self._get(f"/batches/{batch_id}")
        answers = []
        for row in self._pages(f"/batches/{batch_id}/results", "results", 1000):
            custom_id = row["batch_request_id"]
            result = row.get("batch_result") or {}
            completion = (result.get("response") or {}).get("chat_get_completion")
            if completion and not result.get("error"):
                answers.append(_chat_answer(custom_id, completion))
            else:
                # xAI returns only a message, so the bounded retry decides.
                answers.append(failure(
                    custom_id, "batch_request_failed",
                    str(result.get("error") or ""), retryable=True,
                ))
        cancelled = bool(batch.get("cancel_time"))
        return answers, {
            "type": "batch_cancelled" if cancelled else "batch_result_missing",
            "message": batch.get("cancel_by_xai_message")
            or f"Batch {batch_id} ended without this answer",
            "retryable": not cancelled,
        }


class AnthropicBatchSender(BatchSender):
    _RETRYABLE_ERRORS = {
        "api_error", "overloaded_error", "rate_limit_error", "timeout_error",
    }

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        return self.client.messages.batches.create(requests=[
            {
                "custom_id": request.custom_id,
                "params": self.interface.build_request(
                    request.prompt, request.max_new_tokens, request.temperature
                ),
            }
            for request in requests
        ]).id

    def find(self, label: str) -> str | None:
        raise BatchLookupUnsupported("Anthropic batches carry no name to search for")

    def ended(self, batch_id: str) -> bool:
        return (
            self.client.messages.batches.retrieve(batch_id).processing_status == "ended"
        )

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        answers = []
        for row in self.client.messages.batches.results(batch_id):
            result = row.result
            if result.type == "succeeded":
                message = result.message
                answers.append(BatchAnswer(
                    row.custom_id, response=self.interface.message_text(message),
                    prompt_tokens=message.usage.input_tokens,
                    completion_tokens=message.usage.output_tokens,
                    served_model=message.model,
                ))
            elif result.type == "errored":
                error = result.error.error
                answers.append(failure(
                    row.custom_id, error.type, error.message,
                    retryable=error.type in self._RETRYABLE_ERRORS,
                ))
            else:
                answers.append(failure(
                    row.custom_id, f"batch_{result.type}",
                    f"Request {result.type} before it was sent to the model",
                    retryable=result.type == "expired",
                ))
        return answers, {
            "type": "batch_result_missing",
            "message": f"Batch {batch_id} ended without this answer",
            "retryable": True,
        }


class GoogleBatchSender(BatchSender):
    # gRPC codes: deadline exceeded, resource exhausted, aborted, internal,
    # and unavailable.
    _RETRYABLE_CODES = RETRYABLE_STATUS_CODES | {4, 8, 10, 13, 14}
    _END_STATES = {
        "JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED",
        "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
    }

    def _row(self, request: BatchRequest) -> dict[str, Any]:
        config = self.interface.build_config(
            request.max_new_tokens, request.temperature
        ).model_dump(mode="json", by_alias=True, exclude_none=True)
        safety_settings = config.pop("safetySettings")
        return {
            "key": request.custom_id,
            "request": {
                "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
                "generationConfig": config,
                "safetySettings": safety_settings,
            },
        }

    def submit(self, label: str, requests: list[BatchRequest]) -> str:
        uploaded = self.client.files.upload(
            file=io.BytesIO(_jsonl(self._row(request) for request in requests)),
            config={"display_name": label, "mime_type": "jsonl"},
        )
        return self.client.batches.create(
            model=self.interface.model_id, src=uploaded.name,
            config={"display_name": label},
        ).name

    def find(self, label: str) -> str | None:
        for job in self.client.batches.list(config={"page_size": 100}):
            if job.display_name == label:
                return job.name
        return None

    def ended(self, batch_id: str) -> bool:
        return self.client.batches.get(name=batch_id).state.name in self._END_STATES

    def collect(self, batch_id: str) -> tuple[list[BatchAnswer], dict[str, Any]]:
        job = self.client.batches.get(name=batch_id)
        state = job.state.name.removeprefix("JOB_STATE_").lower()
        answers = []
        if job.dest and job.dest.file_name:
            content = self.client.files.download(file=job.dest.file_name)
            answers = [self._answer(row) for row in _rows(content.decode("utf-8"))]
        return answers, {
            "type": f"batch_{state}",
            "message": (job.error.message if job.error else None)
            or f"Batch {batch_id} {state} without this answer",
            "retryable": state in {"succeeded", "partially_succeeded", "expired"},
        }

    def _answer(self, row: dict[str, Any]) -> BatchAnswer:
        response = row.get("response")
        if response is None:
            error = row.get("error") or row.get("status") or {}
            code = error.get("code")
            return failure(
                row["key"], f"google_{code}", str(error.get("message") or ""),
                retryable=code in self._RETRYABLE_CODES,
            )
        candidates = response.get("candidates") or [{}]
        parts = (candidates[0].get("content") or {}).get("parts") or []
        usage = response.get("usageMetadata") or {}
        return BatchAnswer(
            row["key"],
            response="".join(
                part.get("text") or "" for part in parts if not part.get("thought")
            ),
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=output_tokens(
                usage.get("candidatesTokenCount"), usage.get("thoughtsTokenCount")
            ),
            served_model=response.get("modelVersion"),
        )


SENDERS = {
    "openai": OpenAIBatchSender,
    "anthropic": AnthropicBatchSender,
    "google": GoogleBatchSender,
    "xai": XAIBatchSender,
    "alibaba": AlibabaBatchSender,
}


def create_batch_sender(provider: str, interface: Any) -> BatchSender:
    if provider not in SENDERS:
        raise ValueError(f"batch mode does not support provider {provider!r}")
    return SENDERS[provider](interface)
