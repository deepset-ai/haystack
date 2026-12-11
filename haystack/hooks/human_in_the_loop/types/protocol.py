# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Any, Protocol

from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.hooks.human_in_the_loop.dataclasses import ConfirmationUIResult, ToolExecutionDecision


class ConfirmationUI(Protocol):
    """Base class for confirmation UIs."""

    def get_user_confirmation(
        self, tool_name: str, tool_description: str, tool_params: dict[str, Any]
    ) -> ConfirmationUIResult:
        """Get user confirmation for tool execution."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Serialize the UI to a dictionary."""
        return default_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationUI":
        """Deserialize the ConfirmationUI from a dictionary."""
        return default_from_dict(cls, data)


class ConfirmationPolicy(Protocol):
    """Base class for confirmation policies."""

    def should_ask(self, tool_name: str, tool_description: str, tool_params: dict[str, Any]) -> bool:
        """Determine whether to ask for confirmation."""
        ...

    def update_after_confirmation(
        self,
        tool_name: str,  # noqa: ARG002
        tool_description: str,  # noqa: ARG002
        tool_params: dict[str, Any],  # noqa: ARG002
        confirmation_result: ConfirmationUIResult,  # noqa: ARG002
    ) -> None:
        """Update the policy based on the confirmation UI result."""
        return

    def to_dict(self) -> dict[str, Any]:
        """Serialize the policy to a dictionary."""
        return default_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationPolicy":
        """Deserialize the policy from a dictionary."""
        return default_from_dict(cls, data)


class ConfirmationStrategy(Protocol):
    def run(
        self,
        *,
        tool_name: str,
        tool_description: str,
        tool_params: dict[str, Any],
        tool_call_id: str | None = None,
        confirmation_strategy_context: dict[str, Any] | None = None,
    ) -> ToolExecutionDecision:
        """
        Run the confirmation strategy for a given tool and its parameters.

        :param tool_name: The name of the tool to be executed.
        :param tool_description: The description of the tool.
        :param tool_params: The parameters to be passed to the tool.
        :param tool_call_id: Optional unique identifier for the tool call. This can be used to track and correlate
            the decision with a specific tool invocation.
        :param confirmation_strategy_context: Optional context dictionary for passing request-scoped resources
            (e.g., WebSocket connections, async queues) in web/server environments.

        :returns:
            The result of the confirmation strategy (e.g., tool output, rejection message, etc.).
        """
        ...

    async def run_async(
        self,
        *,
        tool_name: str,
        tool_description: str,
        tool_params: dict[str, Any],
        tool_call_id: str | None = None,
        confirmation_strategy_context: dict[str, Any] | None = None,
    ) -> ToolExecutionDecision:
        """
        Async version of run. Run the confirmation strategy for a given tool and its parameters.

        Default implementation calls the sync run() method. Override for true async behavior.

        :param tool_name: The name of the tool to be executed.
        :param tool_description: The description of the tool.
        :param tool_params: The parameters to be passed to the tool.
        :param tool_call_id: Optional unique identifier for the tool call. This can be used to track and correlate
            the decision with a specific tool invocation.
        :param confirmation_strategy_context: Optional context dictionary for passing request-scoped resources
            (e.g., WebSocket connections, async queues) in web/server environments.

        :returns:
            The result of the confirmation strategy (e.g., tool output, rejection message, etc.).
        """
        return await asyncio.to_thread(
            self.run,
            tool_name=tool_name,
            tool_description=tool_description,
            tool_params=tool_params,
            tool_call_id=tool_call_id,
            confirmation_strategy_context=confirmation_strategy_context,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the strategy to a dictionary."""
        ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationStrategy":
        """Deserialize the strategy from a dictionary."""
        ...
