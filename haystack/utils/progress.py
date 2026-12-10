# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from types import TracebackType

from tqdm import tqdm

HAYSTACK_PROGRESS_BARS_ENV_VAR = "HAYSTACK_PROGRESS_BARS"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _resolve_progress_bar(progress_bar: bool | None = None, *, default: bool = True) -> bool:
    """
    Resolve whether a progress bar should be shown.

    An explicit ``progress_bar`` value always wins. Otherwise ``HAYSTACK_PROGRESS_BARS`` is
    consulted (case-insensitive): ``1``/``true``/``yes``/``on`` enable, ``0``/``false``/``no``/``off``
    disable. Missing, empty, or unrecognized values fall back to ``default``.

    :param progress_bar:
        Explicit override from the caller. ``None`` defers to the environment / default.
    :param default:
        Used when neither an explicit value nor a recognized env override is present.
    :returns:
        Whether the progress bar should be enabled.
    """
    if progress_bar is not None:
        return progress_bar

    raw = os.getenv(HAYSTACK_PROGRESS_BARS_ENV_VAR)
    if raw is None:
        return default

    value = raw.strip().lower()
    if not value:
        return default
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


class _PipelineProgressTracker:
    """
    Thin ``tqdm`` wrapper that tracks component executions during a pipeline run.

    ``total_steps`` is typically the number of components (each expected to run once). When a
    pipeline loop causes extra visits, the total grows so the bar never exceeds 100%.
    """

    def __init__(self, total_steps: int, *, enabled: bool) -> None:
        self._bar = tqdm(
            total=max(total_steps, 0),
            desc="Pipeline",
            unit="step",
            disable=not enabled,
            leave=False,
        )

    def set_current(self, component_name: str) -> None:
        """Update the description to the component that is about to run."""
        self._bar.set_description_str(f"Pipeline: {component_name}")

    def advance(self) -> None:
        """Mark the current component as completed."""
        if self._bar.total is not None and self._bar.n >= self._bar.total:
            self._bar.total = self._bar.n + 1
        self._bar.update(1)

    def close(self) -> None:
        self._bar.close()

    def __enter__(self) -> _PipelineProgressTracker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
