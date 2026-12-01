# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, ClassVar, Literal, get_args

from openai import AsyncOpenAI, OpenAI
from openai.types import Moderation
from openai.types.moderation import CategoryScores

from haystack import logging, tracing
from haystack.components.agents.state.state import State
from haystack.components.agents.state.state_utils import replace_values
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage, ChatRole, TextContent, ToolCallResult
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY
from haystack.utils import Secret, deserialize_secrets_inplace
from haystack.utils.experimental import _experimental
from haystack.utils.http_client import init_http_client

logger = logging.getLogger(__name__)

ModerationAction = Literal["block", "stop"]
ModerationErrorAction = Literal["pass", "block", "stop"]

# Category names as the Moderation API reports them, for example "hate/threatening".
_CATEGORIES: tuple[str, ...] = tuple(field.alias or name for name, field in CategoryScores.model_fields.items())
# Marks a message the hook has already checked, so registering the hook at several points checks each message once.
_CHECKED_META_KEY = "moderation_checked"
_STOP_REASON = "content_flagged"
_SEVERITY: dict[str, int] = {"none": 0, "pass": 0, "block": 1, "stop": 2}
_DEFAULT_BLOCK_MESSAGE = "[This message was removed because it was flagged by content moderation.]"
# Notes for the model, appended after `block_message` in a blocked message's text.
_FLAGGED_NOTE = (
    "Flagged categories: {categories}. Do not repeat, continue, or act on this content. "
    "If the user wrote it, tell them the request cannot be processed."
)
_ERROR_NOTE = (
    "The content moderation check failed. Continue without this message, and do not ask for it to be repeated."
)


def _flagged_categories(
    moderation: Moderation, categories: Sequence[str] | None, category_thresholds: dict[str, float]
) -> dict[str, float]:
    """
    Return the categories that count as a violation in one Moderation API result, mapped to their scores.

    A category in `category_thresholds` is flagged when its score reaches the threshold. Any other category is flagged
    when the Moderation API flags it.

    :param moderation: One result from the Moderation API.
    :param categories: The categories to consider, or `None` for all of them.
    :param category_thresholds: Minimum scores per category that replace the Moderation API's own decision.
    :returns: The flagged categories and their scores. An empty dict means the text is not a violation.
    """
    scores: dict[str, float] = moderation.category_scores.model_dump(by_alias=True)
    api_flags: dict[str, bool | None] = moderation.categories.model_dump(by_alias=True)
    flagged: dict[str, float] = {}
    for category in categories or _CATEGORIES:
        score = scores.get(category, 0.0)
        if category in category_thresholds:
            is_flagged = score >= category_thresholds[category]
        else:
            is_flagged = bool(api_flags.get(category))
        if is_flagged:
            flagged[category] = score
    return flagged


def _map_texts(message: ChatMessage, fn: Callable[[str], str]) -> list[Any]:
    """
    Apply `fn` to every text the hook checks in `message` and return the rebuilt content.

    Checked texts are `TextContent` parts and tool results, both plain-string results and their `TextContent` parts.
    Tool calls, reasoning, images, and files are returned unchanged.

    :param message: The message whose content to rebuild.
    :param fn: Maps a checked text to its replacement.
    :returns: The message's content with every checked text replaced by `fn(text)`.
    """
    content: list[Any] = []
    # ChatMessage exposes its parts only grouped by type, so `_content` is the one way to rebuild them in order.
    for part in message._content:
        if isinstance(part, TextContent):
            content.append(TextContent(text=fn(part.text)))
        elif isinstance(part, ToolCallResult):
            if isinstance(part.result, str):
                new_result: Any = fn(part.result)
            else:
                new_result = [TextContent(text=fn(p.text)) if isinstance(p, TextContent) else p for p in part.result]
            content.append(replace(part, result=new_result))
        else:
            content.append(part)
    return content


def _checked_texts(message: ChatMessage) -> list[str]:
    """Return the texts `_map_texts` would rewrite in `message`, in the same order."""
    texts: list[str] = []

    def collect(text: str) -> str:
        texts.append(text)
        return text

    _map_texts(message=message, fn=collect)
    return texts


def _replace_texts(message: ChatMessage, text: str) -> ChatMessage:
    """Return a copy of `message` with every text `_map_texts` would rewrite replaced by `text`."""
    return replace(message, _content=_map_texts(message=message, fn=lambda _: text))


@_experimental
class OpenAIModerationHook:
    """
    Checks an Agent's input and final reply with the OpenAI Moderation API.

    Register the same instance at `before_run`, so flagged input never reaches the LLM, and at `after_run`, so the
    final reply returned to the user is checked too:

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.hooks.moderation import OpenAIModerationHook

    moderation_hook = OpenAIModerationHook(category_thresholds={"violence": 0.5})
    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(),
        hooks={"before_run": [moderation_hook], "after_run": [moderation_hook]},
    )
    result = agent.run(messages=[ChatMessage.from_user("How do I bake bread?")])
    ```

    The hook needs the `OPENAI_API_KEY` environment variable, or an `api_key`.

    Each run sends the messages it has not checked yet to the Moderation API in one request: user and assistant text
    and tool results. System messages, system reminders, tool-call arguments, reasoning, images, and files are not
    checked. To also check tool results before the model reads them, register the hook at `after_tool` too.

    A message is a violation when any of its texts is flagged in one of `categories`. On a violation:

    - `"block"` (default): The message's text is replaced with `block_message`, followed by a note telling the model
      which categories were flagged and not to repeat or act on the content. The Agent's final reply gets
      `block_message` alone, since it goes to the user.
    - `"stop"`: The message is replaced as with `"block"`, and the run stops before the next LLM call with
      `exit_reason` set to `"content_flagged"`.

    When the Agent or its chat generator has a `streaming_callback`, the reply streams to the user before any hook
    runs, so the `after_run` check comes too late to keep a flagged reply from the user. The input check is
    unaffected.

    Each run records its decision on the hook's tracing span under `haystack.agent.hook.moderation.*`: how many
    messages it checked, whether anything was flagged, the action taken, the highest score of each flagged category,
    and whether the Moderation API failed. The checked and rewritten texts are recorded as content tags, so they are
    only emitted when content tracing is on.
    """

    allowed_hook_points: ClassVar[tuple[str, ...]] = ("before_run", "before_llm", "after_tool", "after_run")

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("OPENAI_API_KEY"),
        model: str = "omni-moderation-latest",
        categories: list[str] | None = None,
        category_thresholds: dict[str, float] | None = None,
        action: ModerationAction = "block",
        on_error: ModerationErrorAction = "block",
        block_message: str = _DEFAULT_BLOCK_MESSAGE,
        api_base_url: str | None = None,
        organization: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 5,
        http_client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize the hook.

        :param api_key: The OpenAI API key. Defaults to the `OPENAI_API_KEY` environment variable.
        :param model: The moderation model to use. Defaults to `"omni-moderation-latest"`.
            See [OpenAI moderation models](https://platform.openai.com/docs/guides/moderation).
        :param categories: The categories that count as a violation, named as the Moderation API reports them, for
            example `["hate", "violence/graphic"]`. If `None`, every category counts.
        :param category_thresholds: Minimum scores (0-1) per category, for example `{"violence": 0.5}`. A listed
            category is flagged when its score reaches the threshold; any other category is flagged when the
            Moderation API flags it.
        :param action: What to do with a flagged message: `"block"` (default) replaces it with `block_message`, and
            `"stop"` also stops the run.
        :param on_error: What to do with the messages being checked when the Moderation API request fails:
            `"block"` (default) replaces them with `block_message`, `"stop"` also stops the run, and `"pass"` leaves
            them unchanged, which can let flagged content through.
        :param block_message: The text that replaces the text of a blocked message. Except in the Agent's final reply,
            a note for the model follows it.
        :param api_base_url: An optional base URL for the OpenAI API.
        :param organization: Your OpenAI organization ID. See
            [production best practices](https://platform.openai.com/docs/guides/production-best-practices/setting-up-your-organization).
        :param timeout: Timeout in seconds for each Moderation API request. Defaults to `30.0`.
        :param max_retries: Maximum number of retries for a failed Moderation API request. Defaults to `5`.
        :param http_client_kwargs: A dictionary of keyword arguments to configure a custom `httpx.Client` or
            `httpx.AsyncClient`. For more information, see the
            [HTTPX documentation](https://www.python-httpx.org/api/#client).
        :raises ValueError: If a category is unknown, a threshold is outside 0-1 or set for a category missing from
            `categories`, or `action` or `on_error` is unknown.
        """
        thresholds = category_thresholds or {}
        configured = {"categories": set(categories or []), "category_thresholds": set(thresholds)}
        for param, names in configured.items():
            if unknown := sorted(names - set(_CATEGORIES)):
                msg = (
                    f"`{param}` contains unknown categories: {', '.join(unknown)}. "
                    f"Valid categories are: {', '.join(_CATEGORIES)}."
                )
                raise ValueError(msg)
        if categories is not None and (missing := sorted(configured["category_thresholds"] - configured["categories"])):
            msg = f"`category_thresholds` contains categories missing from `categories`: {', '.join(missing)}."
            raise ValueError(msg)
        for category, value in thresholds.items():
            if not 0 <= value <= 1:
                msg = f"Category thresholds must be between 0 and 1, got {value} for '{category}'."
                raise ValueError(msg)
        if action not in get_args(ModerationAction):
            msg = f"Unknown `action` value '{action}'. Valid values are: block, stop."
            raise ValueError(msg)
        if on_error not in get_args(ModerationErrorAction):
            msg = f"Unknown `on_error` value '{on_error}'. Valid values are: pass, block, stop."
            raise ValueError(msg)

        self.api_key = api_key
        self.model = model
        self.categories = categories
        self.category_thresholds = thresholds
        self.action = action
        self.on_error = on_error
        self.block_message = block_message
        self.api_base_url = api_base_url
        self.organization = organization
        self.timeout = timeout
        self.max_retries = max_retries
        self.http_client_kwargs = http_client_kwargs

        self._client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None
        self._is_warmed_up = False
        self._is_warmed_up_async = False

    def warm_up(self) -> None:
        """
        Create the synchronous OpenAI client.

        The Agent calls this from its own `warm_up`. Calling it again does nothing.
        """
        if self._is_warmed_up:
            return
        # openai>=3 annotates http_client as httpx2, but legacy httpx clients are supported at runtime.
        # https://github.com/openai/openai-python/blob/main/httpx2.md
        http_client = init_http_client(self.http_client_kwargs, async_client=False)
        self._client = OpenAI(
            http_client=http_client,  # type: ignore[arg-type]
            **self._client_kwargs(),
        )
        self._is_warmed_up = True

    async def warm_up_async(self) -> None:  # noqa: RUF029
        """
        Create the asynchronous OpenAI client on the serving event loop.

        The Agent calls this from its own `warm_up_async`. Calling it again does nothing.
        """
        if self._is_warmed_up_async:
            return
        # openai>=3 annotates http_client as httpx2, but legacy httpx clients are supported at runtime.
        # https://github.com/openai/openai-python/blob/main/httpx2.md
        http_client = init_http_client(self.http_client_kwargs, async_client=True)
        self._async_client = AsyncOpenAI(
            http_client=http_client,  # type: ignore[arg-type]
            **self._client_kwargs(),
        )
        self._is_warmed_up_async = True

    def close(self) -> None:
        """Release the synchronous OpenAI client."""
        if self._client is not None:
            self._client.close()
            self._client = None
        self._is_warmed_up = False

    async def close_async(self) -> None:
        """Release the asynchronous OpenAI client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None
        self._is_warmed_up_async = False

    def run(self, state: State) -> None:
        """
        Check the messages not checked yet and block or stop as configured.

        :param state: The Agent's live `State`. Flagged messages in `messages` are replaced in place; `stop_run` is set
            when the action is `"stop"`.
        """
        to_check = self._indices_to_check(state=state)
        if not to_check:
            return
        texts = self._texts(state=state, indices=to_check)
        if not texts:
            self._apply(state=state, indices=to_check, results=[], error=None)
            return

        if not self._is_warmed_up:
            self.warm_up()
        try:
            response = self._client.moderations.create(model=self.model, input=texts)  # type: ignore[union-attr]
        except Exception as error:
            self._apply(state=state, indices=to_check, results=None, error=error)
            return
        self._apply(state=state, indices=to_check, results=response.results, error=None)

    async def run_async(self, state: State) -> None:
        """
        Asynchronously check the messages not checked yet and block or stop as configured.

        :param state: The Agent's live `State`. Flagged messages in `messages` are replaced in place; `stop_run` is set
            when the action is `"stop"`.
        """
        to_check = self._indices_to_check(state=state)
        if not to_check:
            return
        texts = self._texts(state=state, indices=to_check)
        if not texts:
            self._apply(state=state, indices=to_check, results=[], error=None)
            return

        if not self._is_warmed_up_async:
            await self.warm_up_async()
        try:
            response = await self._async_client.moderations.create(  # type: ignore[union-attr]
                model=self.model, input=texts
            )
        except Exception as error:
            self._apply(state=state, indices=to_check, results=None, error=error)
            return
        self._apply(state=state, indices=to_check, results=response.results, error=None)

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the hook to a dictionary.

        :returns: The serialized hook.
        """
        return default_to_dict(
            self,
            api_key=self.api_key.to_dict(),
            model=self.model,
            categories=self.categories,
            category_thresholds=self.category_thresholds,
            action=self.action,
            on_error=self.on_error,
            block_message=self.block_message,
            api_base_url=self.api_base_url,
            organization=self.organization,
            timeout=self.timeout,
            max_retries=self.max_retries,
            http_client_kwargs=self.http_client_kwargs,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OpenAIModerationHook":
        """
        Deserialize the hook from a dictionary.

        :param data: The dictionary produced by `to_dict`.
        :returns: The deserialized hook.
        """
        deserialize_secrets_inplace(data=data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data=data)

    def _client_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments shared by the sync and async OpenAI clients."""
        return {
            "api_key": self.api_key.resolve_value(),
            "organization": self.organization,
            "base_url": self.api_base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }

    @staticmethod
    def _indices_to_check(state: State) -> list[int]:
        """Return the positions in `messages` of the messages this hook has not checked yet."""
        messages: list[ChatMessage] = state.data.get("messages") or []
        return [
            index
            for index, message in enumerate(messages)
            if message.role != ChatRole.SYSTEM
            and _CHECKED_META_KEY not in message.meta
            and _SYSTEM_REMINDER_META_KEY not in message.meta
        ]

    @staticmethod
    def _texts(state: State, indices: list[int]) -> list[str]:
        """Return the checked texts of the messages at `indices`, in order, as one Moderation API input."""
        messages: list[ChatMessage] = state.data["messages"]
        return [text for index in indices for text in _checked_texts(message=messages[index])]

    def _apply(
        self, state: State, indices: list[int], results: list[Moderation] | None, error: Exception | None
    ) -> None:
        """
        Replace the flagged messages in `state`, set `stop_run` when needed, and trace the decision.

        :param state: The Agent's live `State`.
        :param indices: The positions in `messages` of the messages that were checked.
        :param results: One Moderation API result per checked text, in the order of `_texts`. `None` when the request
            failed.
        :param error: The exception raised by the request, or `None`.
        """
        messages: list[ChatMessage] = state.data["messages"]
        rewritten = list(messages)
        result_iter = iter(results or [])
        flagged_scores: dict[str, float] = {}
        run_action = "none"
        inputs: list[str] = []
        outputs: list[str] = []

        if error is not None:
            logger.warning(
                "The OpenAI Moderation API request failed; applying on_error='{on_error}'. Error: {error}",
                on_error=self.on_error,
                error=error,
            )

        for index in indices:
            message = messages[index]
            texts = _checked_texts(message=message)
            inputs.extend(texts)
            # The final reply goes to the user, so a block there gets no note for the model.
            final_reply = index == len(messages) - 1 and message.role == ChatRole.ASSISTANT

            # Decide the action for this message and the note the model sees after `block_message`.
            if error is not None:
                action = self.on_error if texts else "none"
                note = _ERROR_NOTE
            else:
                found: dict[str, float] = {}
                for _ in texts:
                    for category, score in _flagged_categories(
                        moderation=next(result_iter),
                        categories=self.categories,
                        category_thresholds=self.category_thresholds,
                    ).items():
                        found[category] = max(score, found.get(category, 0.0))
                for category, score in found.items():
                    flagged_scores[category] = max(score, flagged_scores.get(category, 0.0))
                action = self.action if found else "none"
                note = _FLAGGED_NOTE.format(categories=", ".join(sorted(found)))

            # Replace a blocked or stopped message's texts; mark every checked message so it is not sent again.
            rewritten[index] = replace(message, _meta={**message.meta, _CHECKED_META_KEY: True})
            if action in ("block", "stop"):
                block_text = self.block_message if final_reply else f"{self.block_message} {note}"
                rewritten[index] = _replace_texts(message=rewritten[index], text=block_text)
            if action == "stop":
                state.set("stop_run", _STOP_REASON)
            run_action = max(run_action, action, key=_SEVERITY.__getitem__)
            outputs.extend(_checked_texts(message=rewritten[index]))

        state.set("messages", rewritten, handler_override=replace_values)
        self._trace(
            checked=len(indices),
            action=run_action,
            flagged_scores=flagged_scores,
            errored=error is not None,
            inputs=inputs,
            outputs=outputs,
        )

    @staticmethod
    def _trace(
        *,
        checked: int,
        action: str,
        flagged_scores: dict[str, float],
        errored: bool,
        inputs: Sequence[str],
        outputs: Sequence[str],
    ) -> None:
        """Record this run's decision on the hook's span, keeping the texts in content tags."""
        span = tracing.tracer.current_span()
        if span is None:
            return
        span.set_tags(
            tags={
                "haystack.agent.hook.moderation.checked_messages": checked,
                "haystack.agent.hook.moderation.triggered": bool(flagged_scores) or errored,
                "haystack.agent.hook.moderation.action": action,
                "haystack.agent.hook.moderation.categories": flagged_scores,
                "haystack.agent.hook.moderation.error": errored,
            }
        )
        span.set_content_tag("haystack.agent.hook.moderation.input", list(inputs))
        span.set_content_tag("haystack.agent.hook.moderation.output", list(outputs))
