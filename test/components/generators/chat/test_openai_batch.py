# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types import Batch, FileObject

from haystack.components.generators.chat.openai_batch import (
    OpenAIBatchChatGenerator,
    _batch_meta,
    _build_jsonl,
    _parse_results,
    _raise_on_failure,
)
from haystack.dataclasses import ChatMessage
from haystack.utils.auth import Secret


def _make_batch(status: str = "validating", **overrides: Any) -> Batch:
    data: dict[str, Any] = {
        "id": "batch-abc123",
        "completion_window": "24h",
        "created_at": 1700000000,
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-input",
        "object": "batch",
        "status": status,
    }
    data.update(overrides)
    return Batch.model_validate(data)


def _make_completed_batch() -> Batch:
    return _make_batch(
        status="completed",
        completed_at=1700000600,
        output_file_id="file-output",
        request_counts={"completed": 2, "failed": 0, "total": 2},
    )


def _make_input_file() -> FileObject:
    return FileObject.model_validate(
        {
            "id": "file-input",
            "object": "file",
            "bytes": 128,
            "created_at": 1700000000,
            "filename": "batch_input.jsonl",
            "purpose": "batch",
            "status": "processed",
        }
    )


def _make_completion_body(content: str, model: str = "gpt-5.6-terra") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _make_output_jsonl() -> bytes:
    # Deliberately out of order: OpenAI doesn't guarantee output ordering
    lines = [
        {
            "custom_id": "request-1",
            "response": {"status_code": 200, "request_id": "req-1", "body": _make_completion_body("Reply two")},
        },
        {
            "custom_id": "request-0",
            "response": {"status_code": 200, "request_id": "req-0", "body": _make_completion_body("Reply one")},
        },
    ]
    return "\n".join(json.dumps(line) for line in lines).encode("utf-8")


@pytest.fixture
def message_sets() -> list[list[ChatMessage]]:
    return [
        [ChatMessage.from_system("You are a helpful assistant"), ChatMessage.from_user("Summarize: one")],
        [ChatMessage.from_user("Summarize: two")],
    ]


@pytest.fixture
def mock_client() -> MagicMock:
    client = MagicMock()
    client.files.create.return_value = _make_input_file()
    client.batches.create.return_value = _make_batch(status="validating")
    client.batches.retrieve.side_effect = [_make_batch(status="in_progress"), _make_completed_batch()]
    client.files.content.return_value.read.return_value = _make_output_jsonl()
    return client


@pytest.fixture
def mock_async_client() -> MagicMock:
    client = MagicMock()
    client.files.create = AsyncMock(return_value=_make_input_file())
    client.batches.create = AsyncMock(return_value=_make_batch(status="validating"))
    client.batches.retrieve = AsyncMock(side_effect=[_make_batch(status="in_progress"), _make_completed_batch()])
    content = MagicMock()
    content.aread = AsyncMock(return_value=_make_output_jsonl())
    client.files.content = AsyncMock(return_value=content)
    return client


class TestOpenAIBatchChatGenerator:
    def test_init_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        assert component.api_key.resolve_value() == "test-api-key"
        assert component.model == "gpt-5.6-terra"
        assert component.api_base_url is None
        assert component.organization is None
        assert not component.generation_kwargs
        assert component.timeout is None
        assert component.max_retries is None
        assert component.poll_interval == 30.0
        assert component.max_wait_seconds == 86400.0
        assert component.completion_window == "24h"
        assert component.http_client_kwargs is None
        assert component.client is None
        assert component.async_client is None

    def test_init_with_parameters(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        monkeypatch.setenv("ENV_VAR", "test-api-key")
        component = OpenAIBatchChatGenerator(
            api_key=Secret.from_env_var("ENV_VAR"),
            model="gpt-5-mini",
            api_base_url="test-base-url",
            organization="test-org",
            generation_kwargs={"temperature": 0.5},
            timeout=40.0,
            max_retries=1,
            poll_interval=5.0,
            max_wait_seconds=3600.0,
            http_client_kwargs={"proxy": "http://example.com:8080"},
        )
        assert component.api_key.resolve_value() == "test-api-key"
        assert component.model == "gpt-5-mini"
        assert component.api_base_url == "test-base-url"
        assert component.organization == "test-org"
        assert component.generation_kwargs == {"temperature": 0.5}
        assert component.timeout == 40.0
        assert component.max_retries == 1
        assert component.poll_interval == 5.0
        assert component.max_wait_seconds == 3600.0
        assert component.completion_window == "24h"
        assert component.http_client_kwargs == {"proxy": "http://example.com:8080"}

    @pytest.mark.parametrize("kwargs", [{"completion_window": "12h"}, {"poll_interval": 0}, {"max_wait_seconds": -1}])
    def test_init_invalid_parameters(self, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        with pytest.raises(ValueError):
            OpenAIBatchChatGenerator(**kwargs)

    def test_to_dict_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.generators.chat.openai_batch.OpenAIBatchChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "model": "gpt-5.6-terra",
                "api_base_url": None,
                "organization": None,
                "generation_kwargs": {},
                "timeout": None,
                "max_retries": None,
                "poll_interval": 30.0,
                "max_wait_seconds": 86400.0,
                "completion_window": "24h",
                "http_client_kwargs": None,
            },
        }

    def test_to_dict_with_parameters(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ENV_VAR", "test-api-key")
        component = OpenAIBatchChatGenerator(
            api_key=Secret.from_env_var("ENV_VAR"),
            model="gpt-5-mini",
            api_base_url="test-base-url",
            organization="test-org",
            generation_kwargs={"temperature": 0.5},
            timeout=40.0,
            max_retries=1,
            poll_interval=5.0,
            max_wait_seconds=3600.0,
            http_client_kwargs={"proxy": "http://example.com:8080"},
        )
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.generators.chat.openai_batch.OpenAIBatchChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["ENV_VAR"], "strict": True, "type": "env_var"},
                "model": "gpt-5-mini",
                "api_base_url": "test-base-url",
                "organization": "test-org",
                "generation_kwargs": {"temperature": 0.5},
                "timeout": 40.0,
                "max_retries": 1,
                "poll_interval": 5.0,
                "max_wait_seconds": 3600.0,
                "completion_window": "24h",
                "http_client_kwargs": {"proxy": "http://example.com:8080"},
            },
        }

    def test_from_dict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        data = {
            "type": "haystack.components.generators.chat.openai_batch.OpenAIBatchChatGenerator",
            "init_parameters": {
                "api_key": {"env_vars": ["OPENAI_API_KEY"], "strict": True, "type": "env_var"},
                "model": "gpt-5-mini",
                "api_base_url": "test-base-url",
                "organization": "test-org",
                "generation_kwargs": {"temperature": 0.5},
                "timeout": 40.0,
                "max_retries": 1,
                "poll_interval": 5.0,
                "max_wait_seconds": 3600.0,
                "completion_window": "24h",
                "http_client_kwargs": None,
            },
        }
        component = OpenAIBatchChatGenerator.from_dict(data)
        assert component.api_key.resolve_value() == "test-api-key"
        assert component.model == "gpt-5-mini"
        assert component.api_base_url == "test-base-url"
        assert component.organization == "test-org"
        assert component.generation_kwargs == {"temperature": 0.5}
        assert component.timeout == 40.0
        assert component.max_retries == 1
        assert component.poll_interval == 5.0
        assert component.max_wait_seconds == 3600.0
        assert component.completion_window == "24h"

    def test_serialization_roundtrip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator(model="gpt-5-mini", poll_interval=5.0, max_wait_seconds=3600.0)
        restored = OpenAIBatchChatGenerator.from_dict(component.to_dict())
        assert restored.model == component.model
        assert restored.poll_interval == component.poll_interval
        assert restored.max_wait_seconds == component.max_wait_seconds
        assert restored.to_dict() == component.to_dict()

    def test_warm_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        with patch(
            "haystack.components.generators.chat.openai_batch.OpenAI", new_callable=MagicMock
        ) as mock_openai_cls:
            component = OpenAIBatchChatGenerator()
            assert component.client is None
            component.warm_up()
            assert component.client is mock_openai_cls.return_value
            mock_openai_cls.assert_called_once()
            assert mock_openai_cls.call_args.kwargs["api_key"] == "test-api-key"

    def test_close(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        mock_client = MagicMock()
        component.client = mock_client
        component.close()
        mock_client.close.assert_called_once()
        assert component.client is None

    def test_run(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator(poll_interval=0.01)
        component.client = mock_client

        result = component.run(message_sets=message_sets)

        # Replies are re-ordered to match the input, even though the output file lists request-1 first
        assert len(result["replies"]) == 2
        assert result["replies"][0][0].text == "Reply one"
        assert result["replies"][1][0].text == "Reply two"
        assert result["replies"][0][0].meta["model"] == "gpt-5.6-terra"
        assert result["replies"][0][0].meta["finish_reason"] == "stop"
        assert result["meta"]["batch_id"] == "batch-abc123"
        assert result["meta"]["status"] == "completed"
        assert result["meta"]["request_counts"] == {"completed": 2, "failed": 0, "total": 2}

        # The JSONL upload carries one line per conversation with a stable custom_id
        _, upload_kwargs = mock_client.files.create.call_args
        assert upload_kwargs["purpose"] == "batch"
        uploaded = upload_kwargs["file"]
        assert uploaded[0] == "batch_input.jsonl"
        payload_lines = uploaded[1].read().decode("utf-8").strip().split("\n")
        assert len(payload_lines) == 2
        first = json.loads(payload_lines[0])
        assert first["custom_id"] == "request-0"
        assert first["method"] == "POST"
        assert first["url"] == "/v1/chat/completions"
        assert first["body"]["model"] == "gpt-5.6-terra"
        assert first["body"]["messages"][0]["role"] == "system"

        mock_client.batches.create.assert_called_once_with(
            input_file_id="file-input", endpoint="/v1/chat/completions", completion_window="24h"
        )
        assert mock_client.batches.retrieve.call_count == 2
        mock_client.files.content.assert_called_once_with("file-output")

    def test_run_with_runtime_generation_kwargs(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator(generation_kwargs={"temperature": 0.5}, poll_interval=0.01)
        component.client = mock_client

        component.run(message_sets=message_sets, generation_kwargs={"max_completion_tokens": 10})

        _, upload_kwargs = mock_client.files.create.call_args
        payload_lines = upload_kwargs["file"][1].read().decode("utf-8").strip().split("\n")
        body = json.loads(payload_lines[0])["body"]
        assert body["temperature"] == 0.5  # init-time kwarg kept
        assert body["max_completion_tokens"] == 10  # runtime kwarg merged in

    def test_run_empty_input(self, monkeypatch: pytest.MonkeyPatch, mock_client: MagicMock) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        component.client = mock_client

        result = component.run(message_sets=[])

        assert result == {"replies": [], "meta": {}}
        mock_client.files.create.assert_not_called()
        mock_client.batches.create.assert_not_called()

    def test_run_empty_conversation_raises(self, monkeypatch: pytest.MonkeyPatch, mock_client: MagicMock) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        component.client = mock_client

        with pytest.raises(ValueError, match="at least one message"):
            component.run(message_sets=[[ChatMessage.from_user("ok")], []])

        mock_client.files.create.assert_not_called()

    def test_run_per_request_error_yields_empty_reply(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        error_lines = [
            {
                "custom_id": "request-0",
                "response": {"status_code": 200, "request_id": "req-0", "body": _make_completion_body("Reply one")},
            },
            {"custom_id": "request-1", "error": {"code": "content_filter", "message": "Blocked by content filter"}},
        ]
        mock_client.files.content.return_value.read.return_value = "\n".join(
            json.dumps(line) for line in error_lines
        ).encode("utf-8")
        component = OpenAIBatchChatGenerator(poll_interval=0.01)
        component.client = mock_client

        result = component.run(message_sets=message_sets)

        assert result["replies"][0][0].text == "Reply one"
        assert result["replies"][1] == []
        assert result["meta"]["status"] == "completed"

    def test_run_non_200_status_yields_empty_reply(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        error_lines = [
            {
                "custom_id": "request-0",
                "response": {"status_code": 200, "request_id": "req-0", "body": _make_completion_body("Reply one")},
            },
            {"custom_id": "request-1", "response": {"status_code": 500, "request_id": "req-1", "body": {}}},
        ]
        mock_client.files.content.return_value.read.return_value = "\n".join(
            json.dumps(line) for line in error_lines
        ).encode("utf-8")
        component = OpenAIBatchChatGenerator(poll_interval=0.01)
        component.client = mock_client

        result = component.run(message_sets=message_sets)

        assert result["replies"][0][0].text == "Reply one"
        assert result["replies"][1] == []

    def test_run_failed_batch_raises(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        failed_batch = _make_batch(
            status="failed",
            errors={"data": [{"code": "invalid_reference", "message": "Input file expired"}], "object": "list"},
        )
        mock_client.batches.retrieve.side_effect = [failed_batch]
        component = OpenAIBatchChatGenerator()
        component.client = mock_client

        with pytest.raises(RuntimeError, match="finished with status 'failed'.*Input file expired"):
            component.run(message_sets=message_sets)

        mock_client.files.content.assert_not_called()

    def test_run_timeout_raises(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        mock_client.batches.retrieve.return_value = _make_batch(status="in_progress")
        mock_client.batches.retrieve.side_effect = None
        component = OpenAIBatchChatGenerator(poll_interval=0.01, max_wait_seconds=0.05)
        component.client = mock_client

        with pytest.raises(TimeoutError, match="did not complete within 0.05s"):
            component.run(message_sets=message_sets)

    async def test_run_async(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_async_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator(poll_interval=0.01)
        component.async_client = mock_async_client

        result = await component.run_async(message_sets=message_sets)

        assert len(result["replies"]) == 2
        assert result["replies"][0][0].text == "Reply one"
        assert result["replies"][1][0].text == "Reply two"
        assert result["meta"]["batch_id"] == "batch-abc123"
        assert result["meta"]["status"] == "completed"
        mock_async_client.files.create.assert_awaited_once()
        mock_async_client.batches.create.assert_awaited_once_with(
            input_file_id="file-input", endpoint="/v1/chat/completions", completion_window="24h"
        )
        assert mock_async_client.batches.retrieve.await_count == 2
        mock_async_client.files.content.assert_awaited_once_with("file-output")

    async def test_run_async_empty_input(self, monkeypatch: pytest.MonkeyPatch, mock_async_client: MagicMock) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = OpenAIBatchChatGenerator()
        component.async_client = mock_async_client

        result = await component.run_async(message_sets=[])

        assert result == {"replies": [], "meta": {}}
        mock_async_client.files.create.assert_not_awaited()

    async def test_run_async_failed_batch_raises(
        self, monkeypatch: pytest.MonkeyPatch, message_sets: list[list[ChatMessage]], mock_async_client: MagicMock
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        failed_batch = _make_batch(status="failed")
        mock_async_client.batches.retrieve = AsyncMock(return_value=failed_batch)
        component = OpenAIBatchChatGenerator()
        component.async_client = mock_async_client

        with pytest.raises(RuntimeError, match="finished with status 'failed'"):
            await component.run_async(message_sets=message_sets)


class TestBatchHelpers:
    def test_build_jsonl(self, message_sets: list[list[ChatMessage]]) -> None:
        payload = _build_jsonl(message_sets, "gpt-5-mini", {"temperature": 0.2})
        lines = payload.read().decode("utf-8").strip().split("\n")
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first == {
            "custom_id": "request-0",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-5-mini",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": "Summarize: one"},
                ],
                "temperature": 0.2,
            },
        }
        second = json.loads(lines[1])
        assert second["custom_id"] == "request-1"
        assert second["body"]["messages"] == [{"role": "user", "content": "Summarize: two"}]

    def test_build_jsonl_converts_pydantic_response_format(self, message_sets: list[list[ChatMessage]]) -> None:
        from pydantic import BaseModel

        class CalendarEvent(BaseModel):
            event_name: str

        payload = _build_jsonl(message_sets, "gpt-5-mini", {"response_format": CalendarEvent})
        body = json.loads(payload.read().decode("utf-8").strip().split("\n")[0])["body"]
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["name"] == "CalendarEvent"
        assert body["response_format"]["json_schema"]["strict"] is True

    def test_parse_results_missing_custom_id(self) -> None:
        output = json.dumps(
            {
                "custom_id": "request-0",
                "response": {"status_code": 200, "request_id": "req-0", "body": _make_completion_body("Only one")},
            }
        )
        replies = _parse_results(output, expected_count=2)
        assert replies[0][0].text == "Only one"
        assert replies[1] == []

    def test_parse_results_empty_output(self) -> None:
        assert _parse_results("", expected_count=1) == [[]]

    def test_raise_on_failure_completed(self) -> None:
        _raise_on_failure(_make_completed_batch())  # no raise

    def test_raise_on_failure_failed(self) -> None:
        failed_batch = _make_batch(
            status="failed", errors={"data": [{"code": "x", "message": "Input file expired"}], "object": "list"}
        )
        with pytest.raises(RuntimeError, match="Input file expired"):
            _raise_on_failure(failed_batch)

    def test_raise_on_failure_no_error_details(self) -> None:
        with pytest.raises(RuntimeError, match="No error details available"):
            _raise_on_failure(_make_batch(status="expired"))

    def test_batch_meta(self) -> None:
        meta = _batch_meta(_make_completed_batch())
        assert meta == {
            "batch_id": "batch-abc123",
            "status": "completed",
            "created_at": 1700000000,
            "completed_at": 1700000600,
            "request_counts": {"completed": 2, "failed": 0, "total": 2},
        }

    def test_batch_meta_no_request_counts(self) -> None:
        meta = _batch_meta(_make_batch(status="validating"))
        assert meta["request_counts"] is None
