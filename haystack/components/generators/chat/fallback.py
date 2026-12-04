# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from haystack import component, default_from_dict, default_to_dict, logging
from haystack.components.generators.chat.types import ChatGenerator
from haystack.components.generators.utils import _normalize_messages, _trace_chat_generator_run
from haystack.core.serialization import component_to_dict
from haystack.dataclasses import ChatMessage, StreamingCallbackT
from haystack.tools import ToolsType
from haystack.utils.async_utils import _execute_component_async
from haystack.utils.deserialization import deserialize_component_inplace

logger = logging.getLogger(__name__)


@component
class FallbackChatGenerator:
    """
    A chat generator wrapper that tries multiple chat generators sequentially.

    It forwards all parameters transparently to the underlying chat generators and returns the first successful result.
    Calls chat generators sequentially until one succeeds. Falls back on any exception raised by a generator.
    You can also enable fallback when any reply is blocked by a content filter or cut short by a token limit.
    If all chat generators fail, it raises a RuntimeError with details.

    Timeout enforcement is fully delegated to the underlying chat generators. The fallback mechanism will only
    work correctly if the underlying chat generators implement proper timeout handling and raise exceptions
    when timeouts occur. For predictable latency guarantees, ensure your chat generators:
    - Support a `timeout` parameter in their initialization
    - Implement timeout as total wall-clock time (shared deadline for both streaming and non-streaming)
    - Raise timeout exceptions (e.g., TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) when exceeded

    Note: Most well-implemented chat generators (OpenAI, Anthropic, Cohere, etc.) support timeout parameters
    with consistent semantics. For HTTP-based LLM providers, a single timeout value (e.g., `timeout=30`)
    typically applies to all connection phases: connection setup, read, write, and pool. For streaming
    responses, read timeout is the maximum gap between chunks. For non-streaming, it's the time limit for
    receiving the complete response.

    Fail over is automatically triggered when a generator raises any exception, including:
    - Timeout errors (if the generator implements and raises them)
    - Rate limit errors (429)
    - Authentication errors (401)
    - Context length errors (400)
    - Server errors (500+)
    - Any other exception
    """

    def __init__(
        self,
        chat_generators: list[ChatGenerator],
        *,
        fallback_on_content_filter: bool = False,
        fallback_on_incomplete_response: bool = False,
    ) -> None:
        """
        Creates an instance of FallbackChatGenerator.

        :param chat_generators: A non-empty list of chat generator components to try in order.
        :param fallback_on_content_filter: Set to True to try the next generator if the provider reports
            that it filtered a response (`finish_reason="content_filter"`).
            When streaming, the callback receives each chunk immediately. If the generator later reports this
            finish reason, the callback has already received those chunks and will also receive any chunks from
            the next generator.
        :param fallback_on_incomplete_response: Set to True to try the next generator if a reply was
            cut short by a token limit (`finish_reason="length"`).
            When streaming, the callback receives each chunk immediately. If the generator later reports this
            finish reason, the callback has already received those chunks and will also receive any chunks from
            the next generator.
        """
        if not chat_generators:
            msg = "'chat_generators' must be a non-empty list"
            raise ValueError(msg)

        self.chat_generators = list(chat_generators)
        self.fallback_on_content_filter = fallback_on_content_filter
        self.fallback_on_incomplete_response = fallback_on_incomplete_response

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component, including nested chat generators."""
        return default_to_dict(
            self,
            fallback_on_content_filter=self.fallback_on_content_filter,
            fallback_on_incomplete_response=self.fallback_on_incomplete_response,
            chat_generators=[
                component_to_dict(gen, name=f"chat_generator_{idx}") for idx, gen in enumerate(self.chat_generators)
            ],
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FallbackChatGenerator:
        """Rebuild the component from a serialized representation, restoring nested chat generators."""
        # Reconstruct nested chat generators from their serialized dicts
        init_params = data.get("init_parameters", {})
        serialized = init_params.get("chat_generators") or []
        deserialized: list[Any] = []
        for g in serialized:
            # Use the generic component deserializer available in Haystack
            holder = {"component": g}
            deserialize_component_inplace(holder, key="component")
            deserialized.append(holder["component"])
        init_params["chat_generators"] = deserialized
        data["init_parameters"] = init_params
        return default_from_dict(cls, data)

    def warm_up(self) -> None:
        """
        Warm up the underlying chat generators.

        A generator that fails to warm up (for example, because its API key is not set) is skipped with a warning,
        so that the remaining generators can still serve requests. The error is raised only if every generator fails.
        """
        self._raise_if_all_failed(self._warm_up_chat_generators())

    def _warm_up_chat_generators(self, *, quiet: bool = False) -> list[Exception]:
        """
        Warm up every chat generator and return the errors of the ones that failed, without raising.

        :param quiet: Log failures at debug level, for the per-request warm-up in `run()`, where the generator
            that did not warm up fails again in the fallback loop and is logged there.
        """
        errors: list[Exception] = []
        for gen in self.chat_generators:
            if hasattr(gen, "warm_up"):
                try:
                    gen.warm_up()
                except Exception as e:  # a failing child must not block the others
                    self._record_warm_up_failure(gen, e, errors, quiet=quiet)
        return errors

    async def warm_up_async(self) -> None:
        """
        Warm up the underlying chat generators on the serving event loop.

        A generator that fails to warm up is skipped with a warning, so that the remaining generators can still
        serve requests. The error is raised only if every generator fails.
        """
        self._raise_if_all_failed(await self._warm_up_chat_generators_async())

    async def _warm_up_chat_generators_async(self, *, quiet: bool = False) -> list[Exception]:
        """Async variant of `_warm_up_chat_generators`."""
        errors: list[Exception] = []
        for gen in self.chat_generators:
            try:
                if hasattr(gen, "warm_up_async"):
                    await gen.warm_up_async()
                elif hasattr(gen, "warm_up"):
                    gen.warm_up()
            except Exception as e:  # a failing child must not block the others
                self._record_warm_up_failure(gen, e, errors, quiet=quiet)
        return errors

    @staticmethod
    def _record_warm_up_failure(gen: Any, error: Exception, errors: list[Exception], *, quiet: bool = False) -> None:
        log = logger.debug if quiet else logger.warning
        log(
            "ChatGenerator {chat_generator} failed to warm up and may be skipped at run time: {error}",
            chat_generator=gen.__class__.__name__,
            error=error,
        )
        errors.append(error)

    def _raise_if_all_failed(self, errors: list[Exception]) -> None:
        if errors and len(errors) == len(self.chat_generators):
            raise errors[-1]

    def close(self) -> None:
        """Release the underlying chat generators' resources."""
        for gen in self.chat_generators:
            if hasattr(gen, "close"):
                gen.close()

    async def close_async(self) -> None:
        """Release the underlying chat generators' async resources."""
        for gen in self.chat_generators:
            if hasattr(gen, "close_async"):
                await gen.close_async()
            elif hasattr(gen, "close"):
                gen.close()

    def _check_finish_reasons(self, replies: list[ChatMessage]) -> None:
        """Raise RuntimeError if any reply matches an enabled fallback condition on finish reason."""
        if not (self.fallback_on_content_filter or self.fallback_on_incomplete_response):
            return
        for reply in replies:
            reason = reply.meta.get("finish_reason")
            if (self.fallback_on_content_filter and reason == "content_filter") or (
                self.fallback_on_incomplete_response and reason == "length"
            ):
                msg = f"Reply has finish_reason={reason!r}"
                raise RuntimeError(msg)

    def _run_single_sync(
        self,
        gen: Any,
        messages: list[ChatMessage],
        generation_kwargs: dict[str, Any] | None,
        tools: ToolsType | None,
        streaming_callback: StreamingCallbackT | None,
    ) -> dict[str, Any]:
        generator_inputs = {
            "messages": messages,
            "generation_kwargs": generation_kwargs,
            "tools": tools,
            "streaming_callback": streaming_callback,
        }
        with _trace_chat_generator_run(chat_generator=gen, generator_inputs=generator_inputs):
            return gen.run(**generator_inputs)

    async def _run_single_async(
        self,
        gen: Any,
        messages: list[ChatMessage],
        generation_kwargs: dict[str, Any] | None,
        tools: ToolsType | None,
        streaming_callback: StreamingCallbackT | None,
    ) -> dict[str, Any]:
        generator_inputs = {
            "messages": messages,
            "generation_kwargs": generation_kwargs,
            "tools": tools,
            "streaming_callback": streaming_callback,
        }
        with _trace_chat_generator_run(chat_generator=gen, generator_inputs=generator_inputs):
            return await _execute_component_async(component_instance=gen, **generator_inputs)

    @component.output_types(replies=list[ChatMessage], meta=dict[str, Any])
    def run(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage] | dict[str, Any]]:
        """
        Execute chat generators sequentially until one succeeds.

        :param messages: The conversation history as a list of ChatMessage instances.
        :param generation_kwargs: Optional parameters for the chat generator (e.g., temperature, max_tokens).
        :param tools: A list of Tool and/or Toolset objects, or a single Toolset for function calling capabilities.
        :param streaming_callback: Optional callable for handling streaming responses.
        :returns: A dictionary with:
            - "replies": Generated ChatMessage instances from the first successful generator.
            - "meta": Execution metadata including successful_chat_generator_index, successful_chat_generator_class,
              total_attempts, failed_chat_generators, plus any metadata from the successful generator.
        :raises RuntimeError: If all chat generators fail.
        """
        self._warm_up_chat_generators(quiet=True)

        messages = _normalize_messages(messages=messages)

        failed: list[str] = []
        last_error: BaseException | None = None

        for idx, gen in enumerate(self.chat_generators):
            gen_name = gen.__class__.__name__
            try:
                result = self._run_single_sync(gen, messages, generation_kwargs, tools, streaming_callback)
                replies = result.get("replies", [])
                self._check_finish_reasons(replies)
                meta = dict(result.get("meta", {}))
                meta.update(
                    {
                        "successful_chat_generator_index": idx,
                        "successful_chat_generator_class": gen_name,
                        "total_attempts": idx + 1,
                        "failed_chat_generators": failed,
                    }
                )
                return {"replies": replies, "meta": meta}
            except Exception as e:  # noqa: BLE001 - fallback logic should handle any exception
                logger.warning(
                    "ChatGenerator {chat_generator} failed with error: {error}", chat_generator=gen_name, error=e
                )
                failed.append(gen_name)
                last_error = e

        failed_names = ", ".join(failed)
        msg = (
            f"All {len(self.chat_generators)} chat generators failed. "
            f"Last error: {last_error}. Failed chat generators: [{failed_names}]"
        )
        raise RuntimeError(msg)

    @component.output_types(replies=list[ChatMessage], meta=dict[str, Any])
    async def run_async(
        self,
        messages: list[ChatMessage] | str,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        streaming_callback: StreamingCallbackT | None = None,
    ) -> dict[str, list[ChatMessage] | dict[str, Any]]:
        """
        Asynchronously execute chat generators sequentially until one succeeds.

        :param messages: The conversation history as a list of ChatMessage instances.
        :param generation_kwargs: Optional parameters for the chat generator (e.g., temperature, max_tokens).
        :param tools: A list of Tool and/or Toolset objects, or a single Toolset for function calling capabilities.
        :param streaming_callback: Optional callable for handling streaming responses.
        :returns: A dictionary with:
            - "replies": Generated ChatMessage instances from the first successful generator.
            - "meta": Execution metadata including successful_chat_generator_index, successful_chat_generator_class,
              total_attempts, failed_chat_generators, plus any metadata from the successful generator.
        :raises RuntimeError: If all chat generators fail.
        """
        await self._warm_up_chat_generators_async(quiet=True)

        messages = _normalize_messages(messages=messages)

        failed: list[str] = []
        last_error: BaseException | None = None

        for idx, gen in enumerate(self.chat_generators):
            gen_name = gen.__class__.__name__
            try:
                result = await self._run_single_async(gen, messages, generation_kwargs, tools, streaming_callback)
                replies = result.get("replies", [])
                self._check_finish_reasons(replies)
                meta = dict(result.get("meta", {}))
                meta.update(
                    {
                        "successful_chat_generator_index": idx,
                        "successful_chat_generator_class": gen_name,
                        "total_attempts": idx + 1,
                        "failed_chat_generators": failed,
                    }
                )
                return {"replies": replies, "meta": meta}
            except Exception as e:  # noqa: BLE001 - fallback logic should handle any exception
                logger.warning(
                    "ChatGenerator {chat_generator} failed with error: {error}", chat_generator=gen_name, error=e
                )
                failed.append(gen_name)
                last_error = e

        failed_names = ", ".join(failed)
        msg = (
            f"All {len(self.chat_generators)} chat generators failed. "
            f"Last error: {last_error}. Failed chat generators: [{failed_names}]"
        )
        raise RuntimeError(msg)
