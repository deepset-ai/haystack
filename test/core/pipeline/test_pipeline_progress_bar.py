# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock, patch

import pytest

from haystack.core.component import component
from haystack.core.pipeline import Pipeline
from haystack.utils.progress import HAYSTACK_PROGRESS_BARS_ENV_VAR, _PipelineProgressTracker


@component
class AddOne:
    @component.output_types(value=int)
    def run(self, value: int) -> dict[str, int]:
        return {"value": value + 1}


@component
class Double:
    @component.output_types(value=int)
    def run(self, value: int) -> dict[str, int]:
        return {"value": value * 2}


def _linear_pipeline() -> Pipeline:
    pipe = Pipeline()
    pipe.add_component("add", AddOne())
    pipe.add_component("double", Double())
    pipe.connect("add.value", "double.value")
    return pipe


def test_run_progress_bar_disabled_by_default(monkeypatch):
    monkeypatch.delenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, raising=False)
    pipe = _linear_pipeline()

    with patch("haystack.core.pipeline.pipeline._PipelineProgressTracker", wraps=_PipelineProgressTracker) as tracker_cls:
        result = pipe.run({"add": {"value": 1}})

    assert result == {"double": {"value": 4}}
    tracker_cls.assert_called_once_with(total_steps=2, enabled=False)


def test_run_progress_bar_explicit_true(monkeypatch):
    monkeypatch.delenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, raising=False)
    pipe = _linear_pipeline()

    with patch("haystack.core.pipeline.pipeline._PipelineProgressTracker") as tracker_cls:
        tracker = MagicMock()
        tracker.__enter__.return_value = tracker
        tracker.__exit__.return_value = None
        tracker_cls.return_value = tracker

        result = pipe.run({"add": {"value": 1}}, progress_bar=True)

    assert result == {"double": {"value": 4}}
    tracker_cls.assert_called_once_with(total_steps=2, enabled=True)
    assert tracker.set_current.call_count == 2
    tracker.set_current.assert_any_call("add")
    tracker.set_current.assert_any_call("double")
    assert tracker.advance.call_count == 2


def test_run_progress_bar_enabled_via_env(monkeypatch):
    monkeypatch.setenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, "1")
    pipe = _linear_pipeline()

    with patch("haystack.core.pipeline.pipeline._PipelineProgressTracker", wraps=_PipelineProgressTracker) as tracker_cls:
        result = pipe.run({"add": {"value": 1}})

    assert result == {"double": {"value": 4}}
    tracker_cls.assert_called_once_with(total_steps=2, enabled=True)


def test_run_progress_bar_explicit_false_overrides_env(monkeypatch):
    monkeypatch.setenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, "1")
    pipe = _linear_pipeline()

    with patch("haystack.core.pipeline.pipeline._PipelineProgressTracker", wraps=_PipelineProgressTracker) as tracker_cls:
        result = pipe.run({"add": {"value": 1}}, progress_bar=False)

    assert result == {"double": {"value": 4}}
    tracker_cls.assert_called_once_with(total_steps=2, enabled=False)


@pytest.mark.asyncio
async def test_run_async_progress_bar_explicit_true(monkeypatch):
    monkeypatch.delenv(HAYSTACK_PROGRESS_BARS_ENV_VAR, raising=False)
    pipe = _linear_pipeline()

    with patch("haystack.core.pipeline.pipeline._PipelineProgressTracker") as tracker_cls:
        tracker = MagicMock()
        tracker.__enter__.return_value = tracker
        tracker.__exit__.return_value = None
        tracker_cls.return_value = tracker

        result = await pipe.run_async({"add": {"value": 1}}, progress_bar=True)

    assert result == {"double": {"value": 4}}
    tracker_cls.assert_called_once_with(total_steps=2, enabled=True)
    assert tracker.set_current.call_count == 2
    assert tracker.advance.call_count == 2
