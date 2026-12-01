# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, ClassVar

from openai import AsyncOpenAI, OpenAI
from openai.types import Moderation
from openai.types.moderation import CategoryScores

from haystack import tracing
from haystack.components.agents.state.state import State
from haystack.components.agents.state.state_utils import replace_values
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage, ChatRole, TextContent, ToolCallResult
from haystack.hooks.utils import _SYSTEM_REMINDER_META_KEY
from haystack.utils import Secret, deserialize_secrets_inplace
from haystack.utils.experimental import _experimental
from haystack.utils.http_client import init_http_client

# Category names as the Moderation API reports them, for example "hate/threatening".
_CATEGORIES: tuple[str, ...] = tuple(field.alias or name for name, field in CategoryScores.model_fields.items())
# Text that replaces a flagged message's text; read by the model or, for the final reply, by the user.
_BLOCK_MESSAGE = "[This message was removed because content moderation flagged it for: {categories}.]"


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


def _latest_indices(messages: list[ChatMessage]) -> list[int]:
    """
    Return the positions of the messages the hook checks: the latest ones the model has not answered yet.

    If the last message is from the assistant, that message alone is returned (the final reply). Otherwise, the
    messages after the last assistant message are returned (new user input or tool results), leaving out system
    messages and system reminders. An empty list is returned for an empty conversation.
    """
    if not messages:
        return []
    if messages[-1].role == ChatRole.ASSISTANT:
        return [len(messages) - 1]
    # Find where the model last spoke; everything after it is new.
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == ChatRole.ASSISTANT:
            start = index + 1
            break
    return [
        index
        for index in range(start, len(messages))
        if messages[index].role != ChatRole.SYSTEM and _SYSTEM_REMINDER_META_KEY not in messages[index].meta
    ]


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
    Checks the messages an Agent sends to its LLM, and its final reply, with the OpenAI Moderation API.

    Register the same instance at `before_llm`, so flagged user input and tool results never reach the LLM, and at
    `after_run`, so the final reply is checked too. The hook needs the `OPENAI_API_KEY` environment variable.

    <!-- test-ignore -->
    ```python
    from haystack.components.agents import Agent
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.hooks.moderation import OpenAIModerationHook

    moderation_hook = OpenAIModerationHook(category_thresholds={"violence": 0.5})
    agent = Agent(
        chat_generator=OpenAIResponsesChatGenerator(),
        hooks={"before_llm": [moderation_hook], "after_run": [moderation_hook]},
    )
    ```

    Each run checks only the latest messages: the final reply if the last message is from the assistant, otherwise
    the messages after the last assistant message (new user input or tool results). System messages and system
    reminders are skipped. A flagged message's text is replaced with a note naming the flagged categories, for example
    "[This message was removed because content moderation flagged it for: violence.]".

    With a `streaming_callback`, the reply reaches the user before `after_run` runs, so only the `before_llm` check
    helps in that mode.
    """

    allowed_hook_points: ClassVar[tuple[str, ...]] = ("before_run", "before_llm", "after_tool", "after_run")

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var("OPENAI_API_KEY"),
        model: str = "omni-moderation-latest",
        categories: list[str] | None = None,
        category_thresholds: dict[str, float] | None = None,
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
            See [OpenAI moderation models](https://developers.openai.com/api/docs/guides/moderation).
        :param categories: The categories that count as a violation, named as the Moderation API reports them, for
            example `["hate", "violence/graphic"]`. If `None`, every category counts. See the
            [supported categories](https://developers.openai.com/api/docs/guides/moderation#review-supported-categories).
        :param category_thresholds: Minimum scores (0-1) per category, for example `{"violence": 0.5}`. A listed
            category is flagged when its score reaches the threshold; any other category is flagged when the
            Moderation API flags it. If `None`, every category uses the Moderation API's own decision.
        :param api_base_url: An optional base URL for the OpenAI API.
        :param organization: Your OpenAI organization ID. See
            [production best practices](https://platform.openai.com/docs/guides/production-best-practices/setting-up-your-organization).
        :param timeout: Timeout in seconds for each Moderation API request. Defaults to `30.0`.
        :param max_retries: Maximum number of retries for a failed Moderation API request. Defaults to `5`.
        :param http_client_kwargs: A dictionary of keyword arguments to configure a custom `httpx.Client` or
            `httpx.AsyncClient`. For more information, see the
            [HTTPX documentation](https://www.python-httpx.org/api/#client).
        :raises ValueError: If a category is unknown, a threshold is outside 0-1 or set for a category missing from
            `categories`.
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

        self.api_key = api_key
        self.model = model
        self.categories = categories
        self.category_thresholds = thresholds
        self.api_base_url = api_base_url
        self.organization = organization
        self.timeout = timeout
        self.max_retries = max_retries
        self.http_client_kwargs = http_client_kwargs

        self._client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None

    def warm_up(self) -> None:
        """
        Create the synchronous OpenAI client.

        The Agent calls this from its own `warm_up`. Calling it again does nothing.
        """
        if self._client is not None:
            return
        # openai>=3 annotates http_client as httpx2, but legacy httpx clients are supported at runtime.
        # https://github.com/openai/openai-python/blob/main/httpx2.md
        http_client = init_http_client(self.http_client_kwargs, async_client=False)
        self._client = OpenAI(
            http_client=http_client,  # type: ignore[arg-type]
            **self._client_kwargs(),
        )

    async def warm_up_async(self) -> None:  # noqa: RUF029
        """
        Create the asynchronous OpenAI client on the serving event loop.

        The Agent calls this from its own `warm_up_async`. Calling it again does nothing.
        """
        if self._async_client is not None:
            return
        # openai>=3 annotates http_client as httpx2, but legacy httpx clients are supported at runtime.
        # https://github.com/openai/openai-python/blob/main/httpx2.md
        http_client = init_http_client(self.http_client_kwargs, async_client=True)
        self._async_client = AsyncOpenAI(
            http_client=http_client,  # type: ignore[arg-type]
            **self._client_kwargs(),
        )

    def close(self) -> None:
        """Release the synchronous OpenAI client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Release the asynchronous OpenAI client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

    def run(self, state: State) -> None:
        """
        Check the latest messages and block the flagged ones.

        :param state: The Agent's live `State`. Flagged messages in `messages` are replaced in place.
        """
        messages: list[ChatMessage] = state.data.get("messages") or []
        indices = _latest_indices(messages=messages)
        texts = [text for index in indices for text in _checked_texts(message=messages[index])]
        if not texts:
            return

        self.warm_up()
        assert self._client is not None  # mypy: _client is built by warm_up above
        response = self._client.moderations.create(model=self.model, input=texts)
        self._apply(state=state, indices=indices, results=response.results)

    async def run_async(self, state: State) -> None:
        """
        Asynchronously check the latest messages and block the flagged ones.

        :param state: The Agent's live `State`. Flagged messages in `messages` are replaced in place.
        """
        messages: list[ChatMessage] = state.data.get("messages") or []
        indices = _latest_indices(messages=messages)
        texts = [text for index in indices for text in _checked_texts(message=messages[index])]
        if not texts:
            return

        await self.warm_up_async()
        assert self._async_client is not None  # mypy: _async_client is built by warm_up_async above
        response = await self._async_client.moderations.create(model=self.model, input=texts)
        self._apply(state=state, indices=indices, results=response.results)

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

    def _apply(self, state: State, indices: list[int], results: list[Moderation]) -> None:
        """
        Block the flagged messages in `state` and trace the decision.

        :param state: The Agent's live `State`.
        :param indices: The positions in `messages` of the messages that were checked.
        :param results: One Moderation API result per checked text, in message order.
        """
        messages: list[ChatMessage] = state.data["messages"]
        rewritten = list(messages)
        result_iter = iter(results)
        flagged_scores: dict[str, float] = {}
        inputs: list[str] = []
        outputs: list[str] = []

        for index in indices:
            message = messages[index]
            texts = _checked_texts(message=message)
            inputs.extend(texts)

            # Results come back one per text, so merge the scores of all texts in this message.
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

            # Replace a flagged message's texts with a note naming the flagged categories.
            if found:
                block_text = _BLOCK_MESSAGE.format(categories=", ".join(sorted(found)))
                rewritten[index] = _replace_texts(message=message, text=block_text)
            outputs.extend(_checked_texts(message=rewritten[index]))

        if flagged_scores:
            state.set("messages", rewritten, handler_override=replace_values)
        self._trace(checked=len(indices), flagged_scores=flagged_scores, inputs=inputs, outputs=outputs)

    @staticmethod
    def _trace(
        *, checked: int, flagged_scores: dict[str, float], inputs: Sequence[str], outputs: Sequence[str]
    ) -> None:
        """Record this run's decision on the hook's span, keeping the texts in content tags."""
        span = tracing.tracer.current_span()
        if span is None:
            return
        span.set_tags(
            tags={
                "haystack.agent.hook.moderation.checked_messages": checked,
                "haystack.agent.hook.moderation.triggered": bool(flagged_scores),
                "haystack.agent.hook.moderation.categories": flagged_scores,
            }
        )
        span.set_content_tag("haystack.agent.hook.moderation.input", list(inputs))
        span.set_content_tag("haystack.agent.hook.moderation.output", list(outputs))
