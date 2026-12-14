# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Protocol

from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage


class PromptInjectionRouter(Protocol):
    """
    Scores chat messages for prompt injection, for a `PromptInjectionHook` or as a routing component.

    A router wraps one detection backend (a local model, an inference server, a cloud guardrail API, ...). It scores
    the messages it is given and nothing else: picking which messages to check and what to do with the verdict is left
    to the caller. As a Pipeline component, a router's `run()` can delegate both to `route_prompt_injection()`.

    A router may also define these optional methods, which `PromptInjectionHook` uses when present:

    - `async def classify_async(self, messages: list[ChatMessage]) -> list[ChatMessage]`: a non-blocking `classify`.
      Without it, the hook runs `classify` in a thread during async Agent runs.
    - `async def warm_up_async(self) -> None`, `def close(self) -> None` and `async def close_async(self) -> None`:
      setup and release of clients or models, alongside `warm_up`.

    Implement both `to_dict` and `from_dict` to make a custom router serializable; the default implementations below
    cover routers whose constructor takes no arguments.
    """

    def warm_up(self) -> None:
        """
        Load the model or create the client the router needs.

        Calling it again does nothing.
        """
        ...

    def classify(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """
        Score every message for prompt injection.

        The text parts of each message and the text of its tool results are checked. A message without text scores
        0.0 and is benign.

        :param messages: The messages to score. They are not modified.
        :returns: Copies of `messages`, in the same order, with these keys added to their meta:
            - `prompt_injection_detected`: Whether the message is an injection.
            - `prompt_injection_score`: The message's injection score, between 0 and 1.
            - `prompt_injection_label`: `"injection"` or `"benign"`.
        :raises Exception: If scoring fails. The router never reports a failure as a verdict.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """Serialize the router to a dictionary."""
        return default_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptInjectionRouter":
        """Deserialize the router from a dictionary."""
        return default_from_dict(cls, data)
