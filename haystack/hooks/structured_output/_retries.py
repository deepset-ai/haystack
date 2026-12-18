# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from uuid import uuid4

from haystack.dataclasses import ChatMessage, ChatRole
from haystack.hooks.utils import _is_real_user_message

_CORRECTION_META_KEY = "structured_output_correction"
_RETRY_META_KEY = "_haystack_structured_output_retries"


def _retry_marker(message: ChatMessage) -> tuple[str, int | None, str | None]:
    """Return the marker's key, cumulative count and optional turn ID, or the first free key."""
    key = _RETRY_META_KEY
    while key in message.meta:
        marker = message.meta[key]
        if isinstance(marker, dict) and marker.get("kind") == "structured_output":
            used = marker.get("used")
            turn_id = marker.get("turn_id")
            valid_turn = isinstance(turn_id, str) and bool(turn_id)
            if not _is_real_user_message(message):
                valid_turn = turn_id is None
            if type(used) is int and used >= 0 and valid_turn:
                return key, used, turn_id
        # Leave caller metadata in place. Readers follow the same lookup after serialization.
        key += "_"
    return key, None, None


def _count_corrections(messages: list[ChatMessage]) -> int:
    """Count corrections in the current turn, stopping at the most recent cumulative count."""
    count = 0
    for index in reversed(range(len(messages))):
        message = messages[index]
        _, used, turn_id = _retry_marker(message)
        if used is not None:
            # A silent window can leave just the task. Appending that same task again starts a
            # new turn, whereas restoring unrelated history in front of it does not.
            if turn_id and any(_retry_marker(messages[i])[2] == turn_id for i in range(index)):
                return count
            return count + used
        if message.is_from(ChatRole.USER) and message.meta.get(_CORRECTION_META_KEY):
            count += 1
        elif _is_real_user_message(message):
            break
    return count


def _preserve_retries(messages: list[ChatMessage], kept: list[ChatMessage]) -> list[ChatMessage] | None:
    """Keep the turn's retry count when trimming messages would change it."""
    used = _count_corrections(messages)
    if used == _count_corrections(kept):
        return kept
    if not kept:
        # A silent window with no task or instructions has nowhere to carry the count.
        return None

    last = kept[-1]
    key, _, turn_id = _retry_marker(last)
    marker = {"kind": "structured_output", "used": used}
    if _is_real_user_message(last):
        marker["turn_id"] = turn_id or uuid4().hex
    kept[-1] = replace(last, _meta={**last.meta, key: marker})
    return kept
