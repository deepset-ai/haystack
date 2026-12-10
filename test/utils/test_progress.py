# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack.utils.progress import (
    HAYSTACK_PROGRESS_BARS_ENV_VAR,
    _PipelineProgressTracker,
    _resolve_progress_bar,
)


@pytest.mark.parametrize(
    ("explicit", "env", "default", "expected"),
    [
        (True, None, False, True),
        (False, None, True, False),
        (None, None, False, False),
        (None, None, True, True),
        (None, "1", False, True),
        (None, "true", False, True),
        (None, "YES", False, True),
        (None, "on", False, True),
        (None, "0", True, False),
        (None, "false", True, False),
        (None, "NO", True, False),
        (None, "off", True, False),
        (None, "  True  ", False, True),
        (None, "", False, False),
        (None, "maybe", False, False),
        (None, "maybe", True, True),
        (True, "0", False, True),
        (False, "1", True, False),
    ],
)
def test_resolve_progress_bar(explicit, env, default, expected, monkeypatch):
    if env is None:
        monkeypatch.delenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, env)

    assert _resolve_progress_bar(explicit, default=default) is expected


def test_pipeline_progress_tracker_grows_total_for_extra_steps():
    tracker = _PipelineProgressTracker(total_steps=1, enabled=True)
    try:
        tracker.set_current("a")
        tracker.advance()
        assert tracker._bar.n == 1
        assert tracker._bar.total == 1

        tracker.set_current("a")
        tracker.advance()
        assert tracker._bar.n == 2
        assert tracker._bar.total == 2
    finally:
        tracker.close()


def test_pipeline_progress_tracker_disabled_is_noop():
    tracker = _PipelineProgressTracker(total_steps=3, enabled=False)
    try:
        tracker.set_current("comp")
        tracker.advance()
        assert tracker._bar.disable is True
    finally:
        tracker.close()
