# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Literal
from unittest.mock import ANY, MagicMock

import pytest
from openai.types import Reasoning, ResponseFormatText
from openai.types.responses import (
    FunctionTool,
    Response,
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseError,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseOutputTextAnnotationAddedEvent,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningTextDeltaEvent,
    ResponseRefusalDeltaEvent,
    ResponseRefusalDoneEvent,
    ResponseStreamEvent,
    ResponseTextConfig,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
    ResponseUsage,
)
from openai.types.responses.response import IncompleteDetails
from openai.types.responses.response_reasoning_item import Content, Summary
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from haystack.components.generators.chat.openai_responses import (
    _convert_chat_message_to_responses_api_format,
    _convert_response_chunk_to_streaming_chunk,
    _convert_response_to_chat_message,
    _convert_streaming_chunks_to_chat_message,
)
from haystack.dataclasses import (
    ChatMessage,
    ChatRole,
    FileContent,
    ImageContent,
    ReasoningContent,
    StreamingChunk,
    TextContent,
    ToolCall,
    ToolCallDelta,
    ToolCallResult,
)


@pytest.fixture
def openai_responses_streaming_chunks_with_tool_call():
    return [
        StreamingChunk(
            content="",
            meta={
                "received_at": ANY,
                "response": {
                    "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                    "created_at": 1761907188.0,
                    "model": "gpt-5-mini-2025-08-07",
                    "object": "response",
                    "output": [],
                    "tools": [
                        {
                            "name": "weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                            "strict": False,
                            "type": "function",
                            "description": "useful to determine the weather in a given location",
                        }
                    ],
                    "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                    "usage": None,
                },
                "sequence_number": 0,
                "type": "response.created",
            },
        ),
        StreamingChunk(
            content="",
            meta={"received_at": ANY},
            index=0,
            start=True,
            reasoning=ReasoningContent(
                reasoning_text="",
                extra={
                    "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                    "summary": [],
                    "type": "reasoning",
                },
            ),
        ),
        StreamingChunk(
            content="",
            meta={"received_at": ANY},
            index=0,
            reasoning=ReasoningContent(
                reasoning_text="",
                extra={
                    "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                    "summary": [],
                    "type": "reasoning",
                },
            ),
        ),
        StreamingChunk(
            content="",
            meta={"received_at": ANY},
            index=1,
            tool_calls=[
                ToolCallDelta(
                    index=1,
                    tool_name="weather",
                    arguments=None,
                    id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                    extra={
                        "arguments": "",
                        "call_id": "call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                        "id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                        "name": "weather",
                        "status": "in_progress",
                        "type": "function_call",
                    },
                )
            ],
            start=True,
        ),
        StreamingChunk(
            content="",
            meta={"received_at": ANY},
            index=1,
            tool_calls=[
                ToolCallDelta(
                    index=1,
                    tool_name=None,
                    arguments='{"city":"Paris"}',
                    id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                    extra={
                        "item_id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                        "output_index": 1,
                        "sequence_number": 5,
                        "type": "response.function_call_arguments.delta",
                        "obfuscation": "PySUcQ59ZZRkOm",
                    },
                )
            ],
        ),
        StreamingChunk(
            content="",
            meta={
                "received_at": ANY,
                "arguments": '{"city":"Paris"}',
                "item_id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                "name": "weather",
                "output_index": 1,
                "sequence_number": 10,
                "type": "response.function_call_arguments.done",
            },
            index=1,
        ),
        StreamingChunk(
            content="",
            meta={
                "received_at": ANY,
                "response": {
                    "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                    "created_at": 1761907188.0,
                    "metadata": {},
                    "model": "gpt-5-mini-2025-08-07",
                    "object": "response",
                    "output": [
                        {
                            "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                            "summary": [],
                            "type": "reasoning",
                        },
                        {
                            "arguments": '{"city":"Paris"}',
                            "call_id": "call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                            "name": "weather",
                            "type": "function_call",
                            "id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                            "status": "completed",
                        },
                    ],
                    "tools": [
                        {
                            "name": "weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": False,
                            },
                            "strict": False,
                            "type": "function",
                            "description": "useful to determine the weather in a given location",
                        }
                    ],
                    "top_p": 1.0,
                    "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                    "usage": {
                        "input_tokens": 62,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 83,
                        "output_tokens_details": {"reasoning_tokens": 64},
                        "total_tokens": 145,
                    },
                    "store": True,
                },
                "sequence_number": 12,
                "type": "response.completed",
            },
            finish_reason="tool_calls",
        ),
    ]


class TestConversionToStreamingChunks:
    def test_interleaved_reasoning_deltas_keep_output_order_without_item_events(self):
        chunks = [
            StreamingChunk(
                content="",
                index=index,
                reasoning=ReasoningContent(
                    reasoning_text=text, extra={"item_id": item_id, "type": "response.reasoning_summary_text.delta"}
                ),
            )
            for index, item_id, text in [
                (2, "rs_a", "second "),
                (0, "rs_z", "first "),
                (2, "rs_a", "item"),
                (0, "rs_z", "item"),
            ]
        ]

        message = _convert_streaming_chunks_to_chat_message(chunks)

        assert _convert_chat_message_to_responses_api_format(message) == [
            {"id": "rs_z", "type": "reasoning", "summary": [{"text": "first item", "type": "summary_text"}]},
            {"id": "rs_a", "type": "reasoning", "summary": [{"text": "second item", "type": "summary_text"}]},
        ]

    @pytest.mark.parametrize("include_added_event", [False, True])
    @pytest.mark.parametrize(("include_summary", "include_deltas"), [(False, False), (True, False), (True, True)])
    def test_multiple_reasoning_items_survive_streaming_round_trip(
        self, include_summary, include_added_event, include_deltas
    ):
        events: list[ResponseStreamEvent] = []
        for index, item_id, encrypted in [(0, "rs_z", "encrypted_z"), (2, "rs_a", "encrypted_a")]:
            if include_added_event:
                events.append(
                    ResponseOutputItemAddedEvent(
                        item=ResponseReasoningItem(id=item_id, summary=[], type="reasoning", status="in_progress"),
                        output_index=index,
                        sequence_number=len(events),
                        type="response.output_item.added",
                    )
                )
            if include_summary and include_deltas:
                for text in ["Thinking ", item_id]:
                    events.append(
                        ResponseReasoningSummaryTextDeltaEvent(
                            delta=text,
                            item_id=item_id,
                            output_index=index,
                            sequence_number=len(events),
                            summary_index=0,
                            type="response.reasoning_summary_text.delta",
                        )
                    )
            events.append(
                ResponseOutputItemDoneEvent(
                    item=ResponseReasoningItem(
                        id=item_id,
                        summary=[Summary(text=f"Thinking {item_id}", type="summary_text")] if include_summary else [],
                        type="reasoning",
                        encrypted_content=encrypted,
                        status="completed",
                    ),
                    output_index=index,
                    sequence_number=len(events),
                    type="response.output_item.done",
                )
            )
            events.append(
                ResponseOutputItemAddedEvent(
                    item=ResponseFunctionToolCall(
                        id=f"fc_{item_id}",
                        call_id=f"call_{index}",
                        name="weather",
                        arguments="{}",
                        type="function_call",
                    ),
                    output_index=index + 1,
                    sequence_number=len(events),
                    type="response.output_item.added",
                )
            )
        chunks: list[StreamingChunk] = []
        for event in events:
            chunks.append(_convert_response_chunk_to_streaming_chunk(event, previous_chunks=chunks))
        original_chunks = [chunk.to_dict() for chunk in chunks]

        message = _convert_streaming_chunks_to_chat_message(chunks)
        replay = _convert_chat_message_to_responses_api_format(message)

        assert len(message.reasonings) == 1
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text == ("Thinking rs_z\n\nThinking rs_a" if include_summary else "")
        assert [item["id"] for item in message.reasoning.extra["reasoning_items"]] == ["rs_z", "rs_a"]
        assert [item["output_index"] for item in message.reasoning.extra["reasoning_items"]] == [0, 2]
        assert [call.id for call in message.tool_calls] == ["fc_rs_z", "fc_rs_a"]
        assert [call.extra for call in message.tool_calls] == [
            {"call_id": "call_0", "output_index": 1},
            {"call_id": "call_2", "output_index": 3},
        ]
        expected = []
        for index, item_id, encrypted in [(0, "rs_z", "encrypted_z"), (2, "rs_a", "encrypted_a")]:
            expected.extend(
                [
                    {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "completed",
                        "encrypted_content": encrypted,
                        "summary": [{"text": f"Thinking {item_id}", "type": "summary_text"}] if include_summary else [],
                    },
                    {
                        "id": f"fc_{item_id}",
                        "call_id": f"call_{index}",
                        "name": "weather",
                        "arguments": "{}",
                        "type": "function_call",
                    },
                ]
            )
        assert replay == expected
        assert _convert_chat_message_to_responses_api_format(ChatMessage.from_dict(message.to_dict())) == expected
        assert [chunk.to_dict() for chunk in chunks] == original_chunks

    @pytest.mark.parametrize(
        ("incomplete_reason", "finish_reason"), [("max_output_tokens", "length"), ("content_filter", "content_filter")]
    )
    def test_convert_incomplete_response_with_finish_reason(
        self, incomplete_reason: Literal["max_output_tokens", "content_filter"], finish_reason: str
    ) -> None:
        response = Response.model_construct(
            output=[],
            output_text=None,
            status="incomplete",
            incomplete_details=IncompleteDetails(reason=incomplete_reason),
        )
        event = ResponseIncompleteEvent.model_construct(response=response, type="response.incomplete")

        chunk = _convert_response_chunk_to_streaming_chunk(event, previous_chunks=[])

        assert chunk.finish_reason == finish_reason
        message = _convert_streaming_chunks_to_chat_message([chunk])
        assert message.meta["finish_reason"] == finish_reason

    def test_convert_failed_response_raises(self) -> None:
        response = Response.model_construct(
            output=[],
            status="failed",
            error=ResponseError(code="server_error", message="The model failed to generate a response."),
        )
        event = ResponseFailedEvent.model_construct(response=response, type="response.failed", sequence_number=1)

        with pytest.raises(RuntimeError, match="server_error: The model failed to generate a response."):
            _convert_response_chunk_to_streaming_chunk(event, previous_chunks=[])

    def test_convert_error_event_raises(self) -> None:
        event = ResponseErrorEvent(
            type="error",
            code="server_error",
            message="The model failed to generate a response.",
            param=None,
            sequence_number=1,
        )

        with pytest.raises(RuntimeError, match="server_error: The model failed to generate a response."):
            _convert_response_chunk_to_streaming_chunk(event, previous_chunks=[])

    def test_convert_streaming_chunks_scans_for_final_response_and_finish_reason(self) -> None:
        chunks = [
            StreamingChunk(content="", meta={"type": "response.created", "received_at": "2026-12-01T10:00:00.000000"}),
            StreamingChunk(
                content="",
                index=0,
                reasoning=ReasoningContent(reasoning_text="", extra={"type": "reasoning"}),
                meta={"received_at": "2026-12-01T10:00:00.050000"},
            ),
            StreamingChunk(content="Hello", meta={"received_at": "2026-12-01T10:00:00.100000"}),
            StreamingChunk(
                content="",
                finish_reason="stop",
                meta={
                    "response": {
                        "id": "resp_123",
                        "output": [],
                        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
                    },
                    "received_at": ANY,
                },
            ),
            StreamingChunk(content="", meta={"type": "trailing.event", "received_at": ANY}),
        ]

        message = _convert_streaming_chunks_to_chat_message(chunks)

        assert message.text == "Hello"
        assert message.meta == {
            "id": "resp_123",
            "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            "finish_reason": "stop",
            "completion_start_time": "2026-12-01T10:00:00.100000",
        }

    @pytest.mark.parametrize(
        ("delta_event", "completed_item"),
        [
            (
                ResponseReasoningTextDeltaEvent(
                    content_index=0,
                    delta="Thinking.",
                    item_id="rs_1",
                    output_index=0,
                    sequence_number=1,
                    type="response.reasoning_text.delta",
                ),
                ResponseReasoningItem(
                    id="rs_1",
                    summary=[],
                    type="reasoning",
                    content=[Content(text="Thinking.", type="reasoning_text")],
                    status="completed",
                ),
            ),
            (
                ResponseReasoningSummaryTextDeltaEvent(
                    delta="Thinking.",
                    item_id="rs_1",
                    output_index=0,
                    sequence_number=1,
                    summary_index=0,
                    type="response.reasoning_summary_text.delta",
                ),
                ResponseReasoningItem(
                    id="rs_1",
                    summary=[Summary(text="Thinking.", type="summary_text")],
                    type="reasoning",
                    status="completed",
                ),
            ),
        ],
    )
    def test_convert_streamed_reasoning_text_is_not_repeated_from_completed_item(
        self,
        delta_event: ResponseReasoningTextDeltaEvent | ResponseReasoningSummaryTextDeltaEvent,
        completed_item: ResponseReasoningItem,
    ) -> None:
        events: list[ResponseStreamEvent] = [
            delta_event,
            ResponseOutputItemDoneEvent(
                item=completed_item, output_index=0, sequence_number=2, type="response.output_item.done"
            ),
        ]

        chunks: list[StreamingChunk] = []
        for event in events:
            chunks.append(_convert_response_chunk_to_streaming_chunk(event, previous_chunks=chunks))

        delta_extra = {key: value for key, value in delta_event.to_dict().items() if key != "delta"}
        assert chunks[0].reasoning == ReasoningContent(reasoning_text="Thinking.", extra=delta_extra)
        assert chunks[1].reasoning == ReasoningContent(reasoning_text="", extra=completed_item.to_dict())
        message = _convert_streaming_chunks_to_chat_message(chunks)
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text == "Thinking."

    @pytest.mark.parametrize("include_done_events", [False, True])
    @pytest.mark.parametrize("part_type", ["summary_text", "reasoning_text"])
    def test_streamed_reasoning_text_matches_final_reasoning_text(
        self, part_type: Literal["summary_text", "reasoning_text"], include_done_events: bool
    ) -> None:
        # rs_a has two parts and rs_b has no text, so the stream must separate parts and skip the empty item
        items = [(0, "rs_a", ["Thinking about A.", "**Next** step."]), (1, "rs_b", []), (2, "rs_c", ["About C."])]
        events: list[ResponseStreamEvent] = []
        for output_index, item_id, parts in items:
            events.append(
                ResponseOutputItemAddedEvent(
                    item=ResponseReasoningItem(id=item_id, summary=[], type="reasoning", status="in_progress"),
                    output_index=output_index,
                    sequence_number=len(events),
                    type="response.output_item.added",
                )
            )
            for part_index, text in enumerate(parts):
                for delta in (text[:5], text[5:]):
                    if part_type == "summary_text":
                        events.append(
                            ResponseReasoningSummaryTextDeltaEvent(
                                delta=delta,
                                item_id=item_id,
                                output_index=output_index,
                                sequence_number=len(events),
                                summary_index=part_index,
                                type="response.reasoning_summary_text.delta",
                            )
                        )
                    else:
                        events.append(
                            ResponseReasoningTextDeltaEvent(
                                content_index=part_index,
                                delta=delta,
                                item_id=item_id,
                                output_index=output_index,
                                sequence_number=len(events),
                                type="response.reasoning_text.delta",
                            )
                        )
            if include_done_events:
                events.append(
                    ResponseOutputItemDoneEvent(
                        item=ResponseReasoningItem(
                            id=item_id,
                            summary=[Summary(text=text, type="summary_text") for text in parts]
                            if part_type == "summary_text"
                            else [],
                            content=[Content(text=text, type="reasoning_text") for text in parts]
                            if part_type == "reasoning_text"
                            else None,
                            type="reasoning",
                            status="completed",
                        ),
                        output_index=output_index,
                        sequence_number=len(events),
                        type="response.output_item.done",
                    )
                )

        chunks: list[StreamingChunk] = []
        for event in events:
            chunks.append(_convert_response_chunk_to_streaming_chunk(event, previous_chunks=chunks))
        message = _convert_streaming_chunks_to_chat_message(chunks)

        streamed_reasoning = "".join(chunk.reasoning.reasoning_text for chunk in chunks if chunk.reasoning)
        assert streamed_reasoning == "Thinking about A.\n\n**Next** step.\n\nAbout C."
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text == streamed_reasoning

    def test_convert_streaming_chunks_to_chat_message_with_tool_call_empty_reasoning(
        self, openai_responses_streaming_chunks_with_tool_call: MagicMock
    ) -> None:

        chat_message = _convert_streaming_chunks_to_chat_message(openai_responses_streaming_chunks_with_tool_call)
        assert chat_message == ChatMessage(
            _role="assistant",  # type: ignore[arg-type]
            _content=[
                ReasoningContent(
                    reasoning_text="",
                    extra={
                        "reasoning_items": [
                            {
                                "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                                "summary": [],
                                "type": "reasoning",
                                "output_index": 0,
                            }
                        ]
                    },
                ),
                ToolCall(
                    tool_name="weather",
                    arguments={"city": "Paris"},
                    id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                    extra={"call_id": "call_OZZXFm7SLb4F3Xg8a9XVVCvv", "output_index": 1},
                ),
            ],
            _name=None,
            _meta={
                "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                "created_at": 1761907188.0,
                "metadata": {},
                "model": "gpt-5-mini-2025-08-07",
                "object": "response",
                "top_p": 1.0,
                "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                "usage": {
                    "input_tokens": 62,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 83,
                    "output_tokens_details": {"reasoning_tokens": 64},
                    "total_tokens": 145,
                },
                "store": True,
                "finish_reason": "tool_calls",
                "completion_start_time": ANY,
            },
        )

    def test_convert_only_text(self) -> None:

        openai_chunks = [
            ResponseCreatedEvent(
                response=Response(  # type: ignore[call-arg]
                    id="resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                    created_at=1762418678.0,
                    metadata={},
                    model="gpt-5-mini-2025-08-07",
                    object="response",
                    output=[],
                    parallel_tool_calls=True,
                    temperature=1.0,
                    tool_choice="auto",
                    tools=[],
                    top_p=1.0,
                    background=False,
                    reasoning=Reasoning(effort="medium", generate_summary=None, summary=None),
                    service_tier="auto",
                    status="in_progress",
                    text=ResponseTextConfig(format=ResponseFormatText(type="text"), verbosity="medium"),
                    top_logprobs=0,
                    truncation="disabled",
                    prompt_cache_retention=None,
                    store=True,
                ),
                sequence_number=0,
                type="response.created",
            ),
            ResponseInProgressEvent(
                response=Response(  # type: ignore[call-arg]
                    id="resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                    created_at=1762418678.0,
                    metadata={},
                    model="gpt-5-mini-2025-08-07",
                    object="response",
                    output=[],
                    parallel_tool_calls=True,
                    temperature=1.0,
                    tool_choice="auto",
                    tools=[],
                    top_p=1.0,
                    background=False,
                    reasoning=Reasoning(effort="medium", generate_summary=None, summary=None),
                    service_tier="auto",
                    status="in_progress",
                    text=ResponseTextConfig(format=ResponseFormatText(type="text"), verbosity="medium"),
                    top_logprobs=0,
                    truncation="disabled",
                    prompt_cache_retention=None,
                    store=True,
                ),
                sequence_number=1,
                type="response.in_progress",
            ),
            ResponseOutputItemAddedEvent(
                item=ResponseReasoningItem(
                    id="rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b", summary=[], type="reasoning"
                ),
                output_index=0,
                sequence_number=2,
                type="response.output_item.added",
            ),
            ResponseOutputItemDoneEvent(
                item=ResponseReasoningItem(
                    id="rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b", summary=[], type="reasoning"
                ),
                output_index=0,
                sequence_number=3,
                type="response.output_item.done",
            ),
            ResponseOutputItemAddedEvent(
                item=ResponseOutputMessage(
                    id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    content=[],
                    role="assistant",
                    status="in_progress",
                    type="message",
                ),
                output_index=1,
                sequence_number=4,
                type="response.output_item.added",
            ),
            ResponseContentPartAddedEvent(
                content_index=0,
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                output_index=1,
                part=ResponseOutputText(annotations=[], text="", type="output_text", logprobs=[]),
                sequence_number=5,
                type="response.content_part.added",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta="Germany",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=6,
                type="response.output_text.delta",
                obfuscation="EV5gCoyiD",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta=":",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=7,
                type="response.output_text.delta",
                obfuscation="EkdNXp1EE2Cgj8z",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta=" Berlin",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=8,
                type="response.output_text.delta",
                obfuscation="1eS0q9aye",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta="\n",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=9,
                type="response.output_text.delta",
                obfuscation="H9Ict3F41DwGS4a",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta="France",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=10,
                type="response.output_text.delta",
                obfuscation="4vxrblWURx",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta=":",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=11,
                type="response.output_text.delta",
                obfuscation="B1CMJsNGhhqIz5K",
            ),
            ResponseTextDeltaEvent(  # type: ignore[call-arg]
                content_index=0,
                delta=" Paris",
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=12,
                type="response.output_text.delta",
                obfuscation="ojbz89bS7j",
            ),
            ResponseTextDoneEvent(
                content_index=0,
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                logprobs=[],
                output_index=1,
                sequence_number=13,
                text="Germany: Berlin\nFrance: Paris",
                type="response.output_text.done",
            ),
            ResponseContentPartDoneEvent(
                content_index=0,
                item_id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                output_index=1,
                part=ResponseOutputText(
                    annotations=[], text="Germany: Berlin\nFrance: Paris", type="output_text", logprobs=[]
                ),
                sequence_number=14,
                type="response.content_part.done",
            ),
            ResponseOutputItemDoneEvent(
                item=ResponseOutputMessage(
                    id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    content=[
                        ResponseOutputText(
                            annotations=[], text="Germany: Berlin\nFrance: Paris", type="output_text", logprobs=[]
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                ),
                output_index=1,
                sequence_number=15,
                type="response.output_item.done",
            ),
            ResponseCompletedEvent(
                response=Response(  # type: ignore[call-arg]
                    id="resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                    created_at=1762418678.0,
                    error=None,
                    incomplete_details=None,
                    instructions=None,
                    metadata={},
                    model="gpt-5-mini-2025-08-07",
                    object="response",
                    output=[
                        ResponseReasoningItem(
                            id="rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b", summary=[], type="reasoning"
                        ),
                        ResponseOutputMessage(
                            id="msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                            content=[
                                ResponseOutputText(
                                    annotations=[],
                                    text="Germany: Berlin\nFrance: Paris",
                                    type="output_text",
                                    logprobs=[],
                                )
                            ],
                            role="assistant",
                            status="completed",
                            type="message",
                        ),
                    ],
                    parallel_tool_calls=True,
                    temperature=1.0,
                    tool_choice="auto",
                    tools=[],
                    top_p=1.0,
                    background=False,
                    reasoning=Reasoning(effort="medium", generate_summary=None, summary=None),
                    safety_identifier=None,
                    service_tier="default",
                    status="completed",
                    text=ResponseTextConfig(format=ResponseFormatText(type="text"), verbosity="medium"),
                    top_logprobs=0,
                    truncation="disabled",
                    usage=ResponseUsage(
                        input_tokens=15,
                        input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
                        output_tokens=77,
                        output_tokens_details=OutputTokensDetails(reasoning_tokens=64),
                        total_tokens=92,
                    ),
                    prompt_cache_retention=None,
                    store=True,
                ),
                sequence_number=16,
                type="response.completed",
            ),
        ]
        streaming_chunks: list[StreamingChunk] = []
        for chunk in openai_chunks:
            streaming_chunk = _convert_response_chunk_to_streaming_chunk(chunk, previous_chunks=streaming_chunks)  # type: ignore[arg-type]
            streaming_chunks.append(streaming_chunk)

        assert streaming_chunks == [
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                        "created_at": 1762418678.0,
                        "metadata": {},
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [],
                        "parallel_tool_calls": True,
                        "temperature": 1.0,
                        "tool_choice": "auto",
                        "tools": [],
                        "top_p": 1.0,
                        "background": False,
                        "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                        "service_tier": "auto",
                        "status": "in_progress",
                        "text": {"format": {"type": "text"}, "verbosity": "medium"},
                        "top_logprobs": 0,
                        "truncation": "disabled",
                        "prompt_cache_retention": None,
                        "store": True,
                    },
                    "sequence_number": 0,
                    "type": "response.created",
                },
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                        "created_at": 1762418678.0,
                        "metadata": {},
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [],
                        "parallel_tool_calls": True,
                        "temperature": 1.0,
                        "tool_choice": "auto",
                        "tools": [],
                        "top_p": 1.0,
                        "background": False,
                        "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                        "service_tier": "auto",
                        "status": "in_progress",
                        "text": {"format": {"type": "text"}, "verbosity": "medium"},
                        "top_logprobs": 0,
                        "truncation": "disabled",
                        "prompt_cache_retention": None,
                        "store": True,
                    },
                    "sequence_number": 1,
                    "type": "response.in_progress",
                },
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=0,
                start=True,
                reasoning=ReasoningContent(
                    reasoning_text="",
                    extra={
                        "id": "rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b",
                        "summary": [],
                        "type": "reasoning",
                    },
                ),
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=0,
                reasoning=ReasoningContent(
                    reasoning_text="",
                    extra={
                        "id": "rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b",
                        "summary": [],
                        "type": "reasoning",
                    },
                ),
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "item": {
                        "id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                        "content": [],
                        "role": "assistant",
                        "status": "in_progress",
                        "type": "message",
                    },
                    "output_index": 1,
                    "sequence_number": 4,
                    "type": "response.output_item.added",
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "content_index": 0,
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "output_index": 1,
                    "part": {"annotations": [], "text": "", "type": "output_text", "logprobs": []},
                    "sequence_number": 5,
                    "type": "response.content_part.added",
                },
                index=1,
            ),
            StreamingChunk(
                content="Germany",
                meta={
                    "content_index": 0,
                    "delta": "Germany",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 6,
                    "type": "response.output_text.delta",
                    "obfuscation": "EV5gCoyiD",
                    "received_at": ANY,
                },
                index=1,
                start=True,
            ),
            StreamingChunk(
                content=":",
                meta={
                    "content_index": 0,
                    "delta": ":",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 7,
                    "type": "response.output_text.delta",
                    "obfuscation": "EkdNXp1EE2Cgj8z",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content=" Berlin",
                meta={
                    "content_index": 0,
                    "delta": " Berlin",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 8,
                    "type": "response.output_text.delta",
                    "obfuscation": "1eS0q9aye",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content="\n",
                meta={
                    "content_index": 0,
                    "delta": "\n",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 9,
                    "type": "response.output_text.delta",
                    "obfuscation": "H9Ict3F41DwGS4a",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content="France",
                meta={
                    "content_index": 0,
                    "delta": "France",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 10,
                    "type": "response.output_text.delta",
                    "obfuscation": "4vxrblWURx",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content=":",
                meta={
                    "content_index": 0,
                    "delta": ":",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 11,
                    "type": "response.output_text.delta",
                    "obfuscation": "B1CMJsNGhhqIz5K",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content=" Paris",
                meta={
                    "content_index": 0,
                    "delta": " Paris",
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 12,
                    "type": "response.output_text.delta",
                    "obfuscation": "ojbz89bS7j",
                    "received_at": ANY,
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "content_index": 0,
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "logprobs": [],
                    "output_index": 1,
                    "sequence_number": 13,
                    "text": "Germany: Berlin\nFrance: Paris",
                    "type": "response.output_text.done",
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "content_index": 0,
                    "item_id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                    "output_index": 1,
                    "part": {
                        "annotations": [],
                        "text": "Germany: Berlin\nFrance: Paris",
                        "type": "output_text",
                        "logprobs": [],
                    },
                    "sequence_number": 14,
                    "type": "response.content_part.done",
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "item": {
                        "id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                        "content": [
                            {
                                "annotations": [],
                                "text": "Germany: Berlin\nFrance: Paris",
                                "type": "output_text",
                                "logprobs": [],
                            }
                        ],
                        "role": "assistant",
                        "status": "completed",
                        "type": "message",
                    },
                    "output_index": 1,
                    "sequence_number": 15,
                    "type": "response.output_item.done",
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_0a8811e62a95217b00690c5ff62c14819596eae387d116f285",
                        "created_at": 1762418678.0,
                        "error": None,
                        "incomplete_details": None,
                        "instructions": None,
                        "metadata": {},
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [
                            {
                                "id": "rs_0a8811e62a95217b00690c5ff70a308195a8207d7eb43f1d5b",
                                "summary": [],
                                "type": "reasoning",
                            },
                            {
                                "id": "msg_0a8811e62a95217b00690c5ff88f6c8195b037e57d327a1ee0",
                                "content": [
                                    {
                                        "annotations": [],
                                        "text": "Germany: Berlin\nFrance: Paris",
                                        "type": "output_text",
                                        "logprobs": [],
                                    }
                                ],
                                "role": "assistant",
                                "status": "completed",
                                "type": "message",
                            },
                        ],
                        "parallel_tool_calls": True,
                        "temperature": 1.0,
                        "tool_choice": "auto",
                        "tools": [],
                        "top_p": 1.0,
                        "background": False,
                        "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                        "safety_identifier": None,
                        "service_tier": "default",
                        "status": "completed",
                        "text": {"format": {"type": "text"}, "verbosity": "medium"},
                        "top_logprobs": 0,
                        "truncation": "disabled",
                        "usage": {
                            "input_tokens": 15,
                            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                            "output_tokens": 77,
                            "output_tokens_details": {"reasoning_tokens": 64},
                            "total_tokens": 92,
                        },
                        "prompt_cache_retention": None,
                        "store": True,
                    },
                    "sequence_number": 16,
                    "type": "response.completed",
                },
                finish_reason="stop",
            ),
        ]

        message = _convert_streaming_chunks_to_chat_message(streaming_chunks)
        assert message.meta["finish_reason"] == "stop"
        assert "annotations" not in message.meta
        assert "annotation_offsets" not in message.meta

    def test_convert_text_with_annotations(self) -> None:
        intro = "Checking official sources."
        text = (
            "- **Python 3.13.0** release date: **October 7, 2024**. "
            "([python.org](https://www.python.org/downloads/release/python-3130/?utm_source=openai))"
        )
        citation = {
            "type": "url_citation",
            "start_index": 55,
            "end_index": 142,
            "title": "Python Release Python 3.13.0 | Python.org",
            "url": "https://www.python.org/downloads/release/python-3130/?utm_source=openai",
        }
        response = Response.model_construct(
            status="completed",
            output=[
                ResponseOutputMessage.model_validate(
                    {
                        "id": "msg_0",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": intro, "annotations": []}],
                    }
                ),
                ResponseOutputMessage.model_validate(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": [citation]}],
                    }
                ),
            ],
        )
        events: list[ResponseStreamEvent] = [
            ResponseTextDeltaEvent(
                type="response.output_text.delta",
                item_id="msg_0",
                output_index=0,
                content_index=0,
                sequence_number=0,
                logprobs=[],
                delta=intro,
            ),
            ResponseTextDeltaEvent(
                type="response.output_text.delta",
                item_id="msg_1",
                output_index=1,
                content_index=0,
                sequence_number=1,
                logprobs=[],
                delta=text,
            ),
            ResponseOutputTextAnnotationAddedEvent.model_validate(
                {
                    "type": "response.output_text.annotation.added",
                    "item_id": "msg_1",
                    "output_index": 1,
                    "content_index": 0,
                    "sequence_number": 2,
                    "annotation_index": 0,
                    "annotation": citation,
                }
            ),
            ResponseCompletedEvent(type="response.completed", response=response, sequence_number=3),
        ]
        chunks: list[StreamingChunk] = []
        for event in events:
            chunks.append(_convert_response_chunk_to_streaming_chunk(chunk=event, previous_chunks=chunks))

        assert chunks[2] == StreamingChunk(content="", index=1, meta={**events[2].to_dict(), "received_at": ANY})
        message = _convert_streaming_chunks_to_chat_message(chunks=chunks)

        assert message.text == intro + text
        assert message.meta == {
            "status": "completed",
            "finish_reason": "stop",
            "annotations": [citation],
            "annotation_offsets": [len(intro)],
            "completion_start_time": ANY,
        }

    def test_streaming_refusal_does_not_duplicate_done_events(self) -> None:
        response = Response(
            id="resp_test",
            created_at=0,
            model="test",
            object="response",
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            status="completed",
            output=[
                ResponseOutputMessage(
                    id="msg",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[ResponseOutputRefusal(type="refusal", refusal="I cannot help.")],
                )
            ],
        )
        events: list[ResponseStreamEvent] = [
            ResponseRefusalDeltaEvent(
                type="response.refusal.delta",
                item_id="msg",
                output_index=0,
                content_index=0,
                sequence_number=index,
                delta=delta,
            )
            for index, delta in enumerate(["I cannot ", "help."])
        ]
        events.extend(
            [
                ResponseRefusalDoneEvent(
                    type="response.refusal.done",
                    item_id="msg",
                    output_index=0,
                    content_index=0,
                    sequence_number=2,
                    refusal="I cannot help.",
                ),
                ResponseCompletedEvent(type="response.completed", sequence_number=3, response=response),
            ]
        )
        chunks: list[StreamingChunk] = []
        for event in events:
            chunks.append(_convert_response_chunk_to_streaming_chunk(chunk=event, previous_chunks=chunks))

        done_chunk = next(chunk for chunk in chunks if chunk.meta.get("type") == "response.refusal.done")
        assert done_chunk.meta["refusal"] == "I cannot help."

        message = _convert_streaming_chunks_to_chat_message(chunks)

        assert message.text is None
        assert message.meta["refusal"] == "I cannot help."
        assert message.meta["finish_reason"] == "content_filter"

    def test_convert_only_function_call(self) -> None:

        chunks = [
            ResponseCreatedEvent(
                response=Response(
                    id="resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                    created_at=1761907188.0,
                    metadata={},
                    model="gpt-5-mini-2025-08-07",
                    object="response",
                    output=[],
                    parallel_tool_calls=True,
                    temperature=1.0,
                    tool_choice="auto",
                    tools=[
                        FunctionTool(
                            name="weather",
                            parameters={
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": False,
                            },
                            strict=False,
                            type="function",
                            description="useful to determine the weather in a given location",
                        )
                    ],
                    reasoning=Reasoning(effort="medium", generate_summary=None, summary=None),
                    usage=None,
                ),
                sequence_number=0,
                type="response.created",
            ),
            ResponseOutputItemAddedEvent(
                item=ResponseReasoningItem(
                    id="rs_095b57053855eac100690491f54e308196878239be3ba6133c", summary=[], type="reasoning"
                ),
                output_index=0,
                sequence_number=2,
                type="response.output_item.added",
            ),
            ResponseOutputItemDoneEvent(
                item=ResponseReasoningItem(
                    id="rs_095b57053855eac100690491f54e308196878239be3ba6133c", summary=[], type="reasoning"
                ),
                output_index=0,
                sequence_number=3,
                type="response.output_item.done",
            ),
            ResponseOutputItemAddedEvent(
                item=ResponseFunctionToolCall(
                    arguments="",
                    call_id="call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                    name="weather",
                    type="function_call",
                    id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                    status="in_progress",
                ),
                output_index=1,
                sequence_number=4,
                type="response.output_item.added",
            ),
            ResponseFunctionCallArgumentsDeltaEvent(  # type: ignore[call-arg]
                delta='{"city":',
                item_id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                output_index=1,
                sequence_number=5,
                type="response.function_call_arguments.delta",
                obfuscation="PySUcQ59ZZRkOm",
            ),
            ResponseFunctionCallArgumentsDeltaEvent(  # type: ignore[call-arg]
                delta='"Paris"}',
                item_id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                output_index=1,
                sequence_number=8,
                type="response.function_call_arguments.delta",
                obfuscation="INeMDAi1uAj",
            ),
            ResponseFunctionCallArgumentsDoneEvent(
                arguments='{"city":"Paris"}',
                item_id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                output_index=1,
                sequence_number=10,
                type="response.function_call_arguments.done",
            ),
            ResponseCompletedEvent(
                response=Response(  # type: ignore[call-arg]
                    id="resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                    created_at=1761907188.0,
                    metadata={},
                    model="gpt-5-mini-2025-08-07",
                    object="response",
                    output=[
                        ResponseReasoningItem(
                            id="rs_095b57053855eac100690491f54e308196878239be3ba6133c", summary=[], type="reasoning"
                        ),
                        ResponseFunctionToolCall(
                            arguments='{"city":"Paris"}',
                            call_id="call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                            name="weather",
                            type="function_call",
                            id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                            status="completed",
                        ),
                    ],
                    parallel_tool_calls=True,
                    temperature=1.0,
                    tool_choice="auto",
                    tools=[
                        FunctionTool(
                            name="weather",
                            parameters={
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                                "additionalProperties": False,
                            },
                            strict=False,
                            type="function",
                            description="useful to determine the weather in a given location",
                        )
                    ],
                    top_p=1.0,
                    reasoning=Reasoning(effort="medium", generate_summary=None, summary=None),
                    usage=ResponseUsage(
                        input_tokens=62,
                        input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
                        output_tokens=83,
                        output_tokens_details=OutputTokensDetails(reasoning_tokens=64),
                        total_tokens=145,
                    ),
                    store=True,
                ),
                sequence_number=12,
                type="response.completed",
            ),
        ]

        streaming_chunks: list[StreamingChunk] = []
        for chunk in chunks:
            streaming_chunk = _convert_response_chunk_to_streaming_chunk(chunk, previous_chunks=streaming_chunks)  # type: ignore[arg-type]
            streaming_chunks.append(streaming_chunk)

        assert streaming_chunks == [
            # TODO Unneeded streaming chunk
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                        "created_at": 1761907188.0,
                        "metadata": {},
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [],
                        "parallel_tool_calls": True,
                        "temperature": 1.0,
                        "tool_choice": "auto",
                        "tools": [
                            {
                                "name": "weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                    "additionalProperties": False,
                                },
                                "strict": False,
                                "type": "function",
                                "description": "useful to determine the weather in a given location",
                            }
                        ],
                        "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                        "usage": None,
                    },
                    "sequence_number": 0,
                    "type": "response.created",
                },
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=0,
                start=True,
                reasoning=ReasoningContent(
                    reasoning_text="",
                    extra={
                        "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                        "summary": [],
                        "type": "reasoning",
                    },
                ),
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=0,
                reasoning=ReasoningContent(
                    reasoning_text="",
                    extra={
                        "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                        "summary": [],
                        "type": "reasoning",
                    },
                ),
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=1,
                tool_calls=[
                    ToolCallDelta(
                        index=1,
                        tool_name="weather",
                        arguments=None,
                        id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                        extra={
                            "arguments": "",
                            "call_id": "call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                            "id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                            "name": "weather",
                            "status": "in_progress",
                            "type": "function_call",
                        },
                    )
                ],
                start=True,
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=1,
                tool_calls=[
                    ToolCallDelta(
                        index=1,
                        tool_name=None,
                        arguments='{"city":',
                        id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                        extra={
                            "item_id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                            "output_index": 1,
                            "sequence_number": 5,
                            "type": "response.function_call_arguments.delta",
                            "obfuscation": "PySUcQ59ZZRkOm",
                        },
                    )
                ],
            ),
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=1,
                tool_calls=[
                    ToolCallDelta(
                        index=1,
                        tool_name=None,
                        arguments='"Paris"}',
                        id="fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                        extra={
                            "item_id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                            "output_index": 1,
                            "sequence_number": 8,
                            "type": "response.function_call_arguments.delta",
                            "obfuscation": "INeMDAi1uAj",
                        },
                    )
                ],
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "arguments": '{"city":"Paris"}',
                    "item_id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                    "output_index": 1,
                    "sequence_number": 10,
                    "type": "response.function_call_arguments.done",
                },
                index=1,
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                        "created_at": 1761907188.0,
                        "metadata": {},
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [
                            {
                                "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                                "summary": [],
                                "type": "reasoning",
                            },
                            {
                                "arguments": '{"city":"Paris"}',
                                "call_id": "call_OZZXFm7SLb4F3Xg8a9XVVCvv",
                                "name": "weather",
                                "type": "function_call",
                                "id": "fc_095b57053855eac100690491f6a224819680e2f9c7cbc5a531",
                                "status": "completed",
                            },
                        ],
                        "parallel_tool_calls": True,
                        "temperature": 1.0,
                        "tool_choice": "auto",
                        "tools": [
                            {
                                "name": "weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                    "additionalProperties": False,
                                },
                                "strict": False,
                                "type": "function",
                                "description": "useful to determine the weather in a given location",
                            }
                        ],
                        "top_p": 1.0,
                        "reasoning": {"effort": "medium", "generate_summary": None, "summary": None},
                        "usage": {
                            "input_tokens": 62,
                            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                            "output_tokens": 83,
                            "output_tokens_details": {"reasoning_tokens": 64},
                            "total_tokens": 145,
                        },
                        "store": True,
                    },
                    "sequence_number": 12,
                    "type": "response.completed",
                },
                finish_reason="tool_calls",
            ),
        ]


class TestResponseToChatMessage:
    @pytest.mark.parametrize("include_summary", [False, True])
    def test_multiple_reasoning_items_survive_response_round_trip(self, include_summary):
        response = Response.model_construct(
            status="completed",
            output=[
                ResponseReasoningItem(
                    id="rs_z",
                    summary=[Summary(text="first", type="summary_text")] if include_summary else [],
                    type="reasoning",
                    encrypted_content="encrypted_z",
                    status="completed",
                ),
                ResponseFunctionToolCall(id="fc_1", call_id="call_1", name="a", arguments="{}", type="function_call"),
                ResponseReasoningItem(
                    id="rs_a",
                    summary=[],
                    content=[Content(text="second", type="reasoning_text")],
                    type="reasoning",
                    encrypted_content="encrypted_a",
                    status="completed",
                ),
                ResponseFunctionToolCall(id="fc_2", call_id="call_2", name="b", arguments="{}", type="function_call"),
            ],
        )

        message = _convert_response_to_chat_message(response)

        assert len(message.reasonings) == 1
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text == ("first\n\nsecond" if include_summary else "second")
        assert message.reasoning.extra == {
            "reasoning_items": [{**response.output[index].to_dict(), "output_index": index} for index in (0, 2)]
        }
        assert [call.extra for call in message.tool_calls] == [
            {"call_id": "call_1", "output_index": 1},
            {"call_id": "call_2", "output_index": 3},
        ]
        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "id": "rs_z",
                "type": "reasoning",
                "encrypted_content": "encrypted_z",
                "status": "completed",
                "summary": [{"text": "first", "type": "summary_text"}] if include_summary else [],
            },
            {"id": "fc_1", "call_id": "call_1", "name": "a", "arguments": "{}", "type": "function_call"},
            {
                "id": "rs_a",
                "type": "reasoning",
                "encrypted_content": "encrypted_a",
                "status": "completed",
                "content": [{"text": "second", "type": "reasoning_text"}],
                "summary": [],
            },
            {"id": "fc_2", "call_id": "call_2", "name": "b", "arguments": "{}", "type": "function_call"},
        ]

    def test_convert_text_with_annotations(self) -> None:
        text = (
            "- **Python 3.13.0** release date: **October 7, 2024**. "
            "([python.org](https://www.python.org/downloads/release/python-3130/?utm_source=openai))"
        )
        citation = {
            "type": "url_citation",
            "start_index": 55,
            "end_index": 142,
            "title": "Python Release Python 3.13.0 | Python.org",
            "url": "https://www.python.org/downloads/release/python-3130/?utm_source=openai",
        }
        response = Response.model_construct(
            status="completed",
            output=[
                ResponseOutputMessage.model_validate(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": [citation]}],
                    }
                )
            ],
        )

        message = _convert_response_to_chat_message(responses=response)

        assert message.text == text
        assert message.meta == {
            "status": "completed",
            "finish_reason": "stop",
            "annotations": [citation],
            "annotation_offsets": [0],
        }

    def test_convert_response_drops_echoed_tools_from_meta(self) -> None:
        response = Response.model_construct(
            id="resp_1",
            status="completed",
            output=[],
            tools=[
                FunctionTool(
                    name="weather",
                    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
                    strict=False,
                    type="function",
                    description="useful to determine the weather in a given location",
                )
            ],
        )

        message = _convert_response_to_chat_message(response)

        assert message.meta == {"id": "resp_1", "status": "completed", "finish_reason": "stop"}

    @pytest.mark.parametrize(
        ("incomplete_reason", "finish_reason"), [("max_output_tokens", "length"), ("content_filter", "content_filter")]
    )
    def test_convert_incomplete_response_with_finish_reason(
        self, incomplete_reason: Literal["max_output_tokens", "content_filter"], finish_reason: str
    ) -> None:
        response = Response.model_construct(
            output=[],
            output_text=None,
            status="incomplete",
            incomplete_details=IncompleteDetails(reason=incomplete_reason),
        )

        message = _convert_response_to_chat_message(response)

        assert message.meta["finish_reason"] == finish_reason

    @pytest.mark.parametrize("arguments", ["", None])
    def test_convert_zero_argument_function_call(self, arguments: str | None) -> None:
        # OpenAI-compatible servers such as vLLM send an empty string or null for a tool with no parameters
        function_call = ResponseFunctionToolCall.model_construct(
            arguments=arguments, call_id="call_1", name="get_time", type="function_call", id="fc_1", status="completed"
        )
        response = Response.model_construct(output=[function_call], output_text=None, status="completed")

        message = _convert_response_to_chat_message(response)

        assert message.tool_calls == [
            ToolCall(id="fc_1", tool_name="get_time", arguments={}, extra={"call_id": "call_1", "output_index": 0})
        ]

    @pytest.mark.parametrize(
        ("summary", "content", "expected_text"),
        [
            ([Summary(text="Summary.", type="summary_text")], None, "Summary."),
            (
                [],
                [
                    Content(text="First step.", type="reasoning_text"),
                    Content(text="Second step.", type="reasoning_text"),
                ],
                "First step.\n\nSecond step.",
            ),
            (
                [Summary(text="Summary.", type="summary_text")],
                [Content(text="Raw reasoning.", type="reasoning_text")],
                "Summary.",
            ),
        ],
    )
    def test_convert_reasoning_item(
        self, summary: list[Summary], content: list[Content] | None, expected_text: str
    ) -> None:
        item = ResponseReasoningItem(id="rs_1", summary=summary, type="reasoning", content=content, status="completed")
        response = Response.model_construct(output=[item], output_text=None, status="completed")

        message = _convert_response_to_chat_message(response)

        extra = {"reasoning_items": [{**item.to_dict(), "output_index": 0}]}
        assert message.reasoning == ReasoningContent(reasoning_text=expected_text, extra=extra)

    def test_convert_response_with_refusal(self) -> None:
        response = Response(
            id="resp_test",
            created_at=0,
            model="test",
            object="response",
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            status="completed",
            output=[
                ResponseOutputMessage(
                    id="msg",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[ResponseOutputRefusal(type="refusal", refusal="I cannot help.")],
                )
            ],
        )
        message = _convert_response_to_chat_message(response)
        assert message.text is None
        assert message.meta["refusal"] == "I cannot help."
        assert message.meta["finish_reason"] == "content_filter"

    def test_convert_system_message(self) -> None:

        message = ChatMessage.from_system("You are good assistant")
        assert _convert_chat_message_to_responses_api_format(message) == [
            {"role": "system", "content": "You are good assistant"}
        ]

    def test_convert_user_message(self) -> None:

        message = ChatMessage.from_user("I have a question")
        assert _convert_chat_message_to_responses_api_format(message) == [
            {"role": "user", "content": [{"type": "input_text", "text": "I have a question"}]}
        ]

    def test_convert_multimodal_user_message(self, base64_image_string: str) -> None:

        message = ChatMessage.from_user(
            content_parts=[
                TextContent("I have a question"),
                ImageContent(base64_image=base64_image_string, detail="auto"),
            ]
        )
        assert message.to_openai_dict_format() == {
            "role": "user",
            "content": [
                {"type": "text", "text": "I have a question"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_image_string}", "detail": "auto"},
                },
            ],
        }

        # image content only should be supported as well
        message = ChatMessage.from_user(content_parts=[ImageContent(base64_image=base64_image_string, detail="auto")])
        assert message.to_openai_dict_format() == {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64_image_string}", "detail": "auto"},
                }
            ],
        }

    def test_convert_user_message_with_file_content(self, base64_pdf_string: str) -> None:

        message = ChatMessage.from_user(
            content_parts=[FileContent(base64_data=base64_pdf_string, mime_type="application/pdf", filename="test.pdf")]
        )
        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "test.pdf",
                        "file_data": f"data:application/pdf;base64,{base64_pdf_string}",
                    }
                ],
            }
        ]

    def test_convert_user_message_with_file_content_no_filename(self, base64_pdf_string: str) -> None:

        message = ChatMessage.from_user(
            content_parts=[FileContent(base64_data=base64_pdf_string, mime_type="application/pdf")]
        )
        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "filename",
                        "file_data": f"data:application/pdf;base64,{base64_pdf_string}",
                    }
                ],
            }
        ]

    def test_convert_assistant_message(self) -> None:

        message = ChatMessage.from_assistant(text="I have an answer", meta={"finish_reason": "stop"})
        assert _convert_chat_message_to_responses_api_format(message) == [
            {"role": "assistant", "content": "I have an answer"}
        ]

    def test_convert_assistant_message_with_refusal(self) -> None:
        message = ChatMessage.from_assistant(meta={"refusal": "I cannot help."})
        assert _convert_chat_message_to_responses_api_format(message) == [
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot help."}]}
        ]

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            (
                ChatMessage.from_user("I have a question", name="bob"),
                [{"role": "user", "content": [{"type": "input_text", "text": "I have a question"}]}],
            ),
            (ChatMessage.from_system("Be brief.", name="sys"), [{"role": "system", "content": "Be brief."}]),
            (ChatMessage.from_assistant(text="Hello!", name="helper"), [{"role": "assistant", "content": "Hello!"}]),
            (
                ChatMessage.from_assistant(text="Cannot help.", name="helper", meta={"refusal": "policy"}),
                [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "Cannot help.", "annotations": []},
                            {"type": "refusal", "refusal": "policy"},
                        ],
                    }
                ],
            ),
        ],
    )
    def test_convert_named_messages_omits_name_field(
        self, message: ChatMessage, expected: list[dict[str, Any]]
    ) -> None:
        converted = _convert_chat_message_to_responses_api_format(message)
        assert converted == expected
        assert all("name" not in item for item in converted)

    def test_convert_assistant_message_w_tool_call(self) -> None:

        chat_message = ChatMessage(
            _role=ChatRole.ASSISTANT,
            _content=[
                TextContent(text="I need to use the functions.weather tool."),
                ReasoningContent(
                    reasoning_text="I need to use the functions.weather tool.",
                    extra={"id": "rs_0d13efdd", "type": "reasoning"},
                ),
                ToolCall(
                    tool_name="weather",
                    arguments={"location": "Berlin"},
                    id="fc_0d13efdd",
                    extra={"call_id": "call_a82vwFAIzku9SmBuQuecQSRq"},
                ),
            ],
            _name=None,
            # some keys are removed to keep the test concise
            _meta={
                "id": "resp_0d13efdd97aa4",
                "created_at": 1761148307.0,
                "model": "gpt-5-mini-2025-08-07",
                "object": "response",
                "parallel_tool_calls": True,
                "temperature": 1.0,
                "tool_choice": "auto",
                "tools": [
                    {
                        "name": "weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                            "additionalProperties": False,
                        },
                        "strict": False,
                        "type": "function",
                        "description": "A tool to get the weather",
                    }
                ],
                "top_p": 1.0,
                "reasoning": {"effort": "low", "summary": "detailed"},
                "usage": {"input_tokens": 59, "output_tokens": 19, "total_tokens": 78},
                "store": True,
            },
        )
        responses_api_format = _convert_chat_message_to_responses_api_format(chat_message)
        assert responses_api_format == [
            {
                "id": "rs_0d13efdd",
                "type": "reasoning",
                "summary": [{"text": "I need to use the functions.weather tool.", "type": "summary_text"}],
            },
            {
                "type": "function_call",
                "name": "weather",
                "arguments": '{"location": "Berlin"}',
                "id": "fc_0d13efdd",
                "call_id": "call_a82vwFAIzku9SmBuQuecQSRq",
            },
            {"content": "I need to use the functions.weather tool.", "role": "assistant"},
        ]

    def test_convert_assistant_message_reasoning_strips_invalid_streaming_fields(self) -> None:

        chat_message = ChatMessage(
            _role=ChatRole.ASSISTANT,
            _content=[
                ReasoningContent(
                    reasoning_text="Let me think.",
                    extra={
                        "id": "rs_abc",
                        "type": "reasoning",
                        "encrypted_content": "enc123",
                        "status": "completed",
                        "item_id": "some_item",
                        "output_index": 0,
                        "summary_index": 1,
                        "event_id": "ev_xyz",
                        "sequence_number": 42,
                    },
                )
            ],
        )
        result = _convert_chat_message_to_responses_api_format(chat_message)
        assert result == [
            {
                "id": "rs_abc",
                "type": "reasoning",
                "encrypted_content": "enc123",
                "status": "completed",
                "summary": [{"text": "Let me think.", "type": "summary_text"}],
            }
        ]

    def test_convert_reasoning_text_content_round_trip_without_duplicate_summary(self) -> None:
        item = ResponseReasoningItem(
            id="rs_1",
            summary=[],
            type="reasoning",
            content=[Content(text="Thinking.", type="reasoning_text")],
            status="completed",
        )
        response = Response.model_construct(output=[item], output_text=None, status="completed")

        message = _convert_response_to_chat_message(response)

        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "id": "rs_1",
                "type": "reasoning",
                "content": [{"text": "Thinking.", "type": "reasoning_text"}],
                "status": "completed",
                "summary": [],
            }
        ]

    @pytest.mark.parametrize(
        "reasoning_extra",
        [
            {},
            # reasoning produced by AmazonBedrockChatGenerator
            {"signature": "EqQBCkYIBxgC"},
            {"type": "reasoning"},
            {"type": "thinking", "id": "foreign_id"},
        ],
    )
    def test_convert_messages_from_other_providers(self, reasoning_extra: dict[str, Any]) -> None:
        tool_call = ToolCall(id="tooluse_abc123", tool_name="weather", arguments={"location": "Berlin"})
        assistant_message = ChatMessage.from_assistant(
            tool_calls=[tool_call], reasoning=ReasoningContent(reasoning_text="Let me think.", extra=reasoning_extra)
        )
        tool_message = ChatMessage.from_tool(tool_result="sunny", origin=tool_call)

        assert _convert_chat_message_to_responses_api_format(assistant_message) == [
            {
                "type": "function_call",
                "name": "weather",
                "arguments": '{"location": "Berlin"}',
                "call_id": "tooluse_abc123",
            }
        ]
        assert _convert_chat_message_to_responses_api_format(tool_message) == [
            {
                "type": "function_call_output",
                "call_id": "tooluse_abc123",
                "output": [{"type": "input_text", "text": "sunny"}],
            }
        ]

    def test_convert_tool_message(self) -> None:

        tool_call_result = ChatMessage(
            _role=ChatRole.TOOL,
            _content=[
                ToolCallResult(
                    result="result",
                    origin=ToolCall(
                        id="fc_0d13efdd",
                        tool_name="weather",
                        arguments={"location": "Berlin"},
                        extra={"call_id": "call_a82vwFAIzku9SmBuQuecQSRq"},
                    ),
                    error=False,
                )
            ],
        )

        assert _convert_chat_message_to_responses_api_format(tool_call_result) == [
            {
                "call_id": "call_a82vwFAIzku9SmBuQuecQSRq",
                "output": [{"type": "input_text", "text": "result"}],
                "type": "function_call_output",
            }
        ]

    def test_convert_tool_message_list_with_image(self, base64_image_string: str) -> None:

        tool_result: list[TextContent | ImageContent] = [
            TextContent(text="first result"),
            ImageContent(base64_image=base64_image_string, mime_type="image/png"),
        ]
        message = ChatMessage.from_tool(
            tool_result=tool_result,
            origin=ToolCall(
                tool_name="mytool", arguments={}, id="123", extra={"call_id": "call_a82vwFAIzku9SmBuQuecQSRq"}
            ),
            error=False,
        )

        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "call_id": "call_a82vwFAIzku9SmBuQuecQSRq",
                "output": [
                    {"type": "input_text", "text": "first result"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{base64_image_string}"},
                ],
                "type": "function_call_output",
            }
        ]

    def test_convert_tool_message_list_with_file(self, base64_pdf_string: str) -> None:

        tool_result: list[TextContent | FileContent] = [
            TextContent(text="first result"),
            FileContent(base64_data=base64_pdf_string, mime_type="application/pdf", filename="guide.pdf"),
        ]
        message = ChatMessage.from_tool(
            tool_result=tool_result,
            origin=ToolCall(
                tool_name="mytool", arguments={}, id="123", extra={"call_id": "call_a82vwFAIzku9SmBuQuecQSRq"}
            ),
            error=False,
        )

        assert _convert_chat_message_to_responses_api_format(message) == [
            {
                "call_id": "call_a82vwFAIzku9SmBuQuecQSRq",
                "output": [
                    {"type": "input_text", "text": "first result"},
                    {
                        "type": "input_file",
                        "filename": "guide.pdf",
                        "file_data": f"data:application/pdf;base64,{base64_pdf_string}",
                    },
                ],
                "type": "function_call_output",
            }
        ]

    def test_convert_contentless_assistant_message(self) -> None:
        # A Chat Generator that discards a malformed tool call returns a contentless reply. The API rejects an input
        # item with no `content`, so it is sent with empty content.
        message = ChatMessage.from_assistant(text=None)
        assert _convert_chat_message_to_responses_api_format(message) == [{"role": "assistant", "content": ""}]

    def test_convert_reasoning_only_message_adds_no_empty_message(self) -> None:
        # Reasoning already produces an input item, so no empty assistant message is appended alongside it.
        message = ChatMessage.from_assistant(
            reasoning=ReasoningContent(reasoning_text="thinking", extra={"id": "rs_1", "type": "reasoning"})
        )
        assert _convert_chat_message_to_responses_api_format(message) == [
            {"id": "rs_1", "type": "reasoning", "summary": [{"text": "thinking", "type": "summary_text"}]}
        ]

    def test_convert_invalid(self) -> None:
        message = ChatMessage(_role=ChatRole.USER, _content=[])
        with pytest.raises(ValueError):
            _convert_chat_message_to_responses_api_format(message)

        message = ChatMessage(
            _role=ChatRole.USER,
            _content=[
                TextContent(text="I have an answer"),
                ToolCallResult(
                    result="I have another answer",
                    origin=ToolCall(id="123", tool_name="mytool", arguments={"a": 1}),
                    error=False,
                ),
            ],
        )
        with pytest.raises(ValueError):
            _convert_chat_message_to_responses_api_format(message)

    def test_convert_streaming_chunks_to_chat_message_preserves_encrypted_content(self) -> None:
        """Test that encrypted_content in reasoning extra is preserved during streaming conversion."""
        chunks = [
            StreamingChunk(
                content="",
                meta={"received_at": ANY},
                index=0,
                start=True,
                reasoning=ReasoningContent(
                    reasoning_text="",
                    extra={
                        "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                        "type": "reasoning",
                        "encrypted_content": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",  # Simulated encrypted reasoning
                        "status": "in_progress",
                    },
                ),
            ),
            StreamingChunk(
                content="",
                meta={
                    "received_at": ANY,
                    "response": {
                        "id": "resp_095b57053855eac100690491f4e22c8196ac124365e8c70424",
                        "created_at": 1761907188.0,
                        "model": "gpt-5-mini-2025-08-07",
                        "object": "response",
                        "output": [
                            {
                                "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                                "type": "reasoning",
                                "encrypted_content": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                                "status": "completed",
                            }
                        ],
                    },
                    "sequence_number": 16,
                    "type": "response.completed",
                },
                finish_reason="stop",
            ),
        ]

        message = _convert_streaming_chunks_to_chat_message(chunks)

        # Verify reasoning content exists and has the correct structure
        assert message.reasoning is not None
        assert message.reasoning.reasoning_text == ""

        # Verify encrypted_content is preserved along with id and type
        assert message.reasoning.extra["reasoning_items"] == [
            {
                "id": "rs_095b57053855eac100690491f54e308196878239be3ba6133c",
                "type": "reasoning",
                "encrypted_content": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                "status": "in_progress",
                "output_index": 0,
                "summary": [],
            }
        ]

    def test_encrypted_content_preserved_through_full_streaming_pipeline(self) -> None:
        """
        Feeds real OpenAI event objects through the full pipeline:

         _convert_response_chunk_to_streaming_chunk → _convert_streaming_chunks_to_chat_message

        to verify encrypted_content survives end-to-end.
        """
        REASONING_ID = "rs_abc123"
        ENCRYPTED = "eyJhbGciOiJIUzI1NiJ9.encrypted_reasoning"

        openai_events = [
            # reasoning item starts — encrypted_content not yet available
            ResponseOutputItemAddedEvent(
                item=ResponseReasoningItem(id=REASONING_ID, summary=[], type="reasoning", status="in_progress"),
                output_index=0,
                sequence_number=0,
                type="response.output_item.added",
            ),
            # reasoning item finishes — encrypted_content is now populated
            ResponseOutputItemDoneEvent(
                item=ResponseReasoningItem(
                    id=REASONING_ID, summary=[], type="reasoning", encrypted_content=ENCRYPTED, status="completed"
                ),
                output_index=0,
                sequence_number=1,
                type="response.output_item.done",
            ),
        ]

        streaming_chunks: list[StreamingChunk] = []
        for event in openai_events:
            chunk = _convert_response_chunk_to_streaming_chunk(event, previous_chunks=streaming_chunks)  # type: ignore[arg-type]
            streaming_chunks.append(chunk)

        # The done chunk must carry reasoning so encrypted_content reaches the assembly step
        done_chunk = streaming_chunks[1]
        assert done_chunk.reasoning is not None, (
            "response.output_item.done for reasoning must produce a StreamingChunk with reasoning set; "
            "without this, encrypted_content is silently dropped before assembly"
        )
        assert done_chunk.reasoning.extra.get("encrypted_content") == ENCRYPTED

        message = _convert_streaming_chunks_to_chat_message(streaming_chunks)

        assert message.reasoning is not None
        assert message.reasoning.extra["reasoning_items"][0]["id"] == REASONING_ID
        assert message.reasoning.extra["reasoning_items"][0]["encrypted_content"] == ENCRYPTED, (
            "encrypted_content was dropped — the response.output_item.done event for reasoning items "
            "must be handled in _convert_response_chunk_to_streaming_chunk"
        )
