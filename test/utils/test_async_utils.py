# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextvars
import logging

import pytest

from haystack.utils.async_utils import _execute_component_async, _gather_tasks_with_cancel

_test_context_var: contextvars.ContextVar[str] = contextvars.ContextVar("_test_context_var", default="unset")


class ComponentReadingContextVar:
    def run(self, **kwargs):
        # Read inside the executor thread — only visible if the calling context was copied.
        return {"value": _test_context_var.get()}


class ComponentWithRunAsync:
    def run(self, **kwargs):
        return {"path": "sync", "kwargs": kwargs}

    async def run_async(self, **kwargs):
        return {"path": "async", "kwargs": kwargs}


class ComponentWithoutRunAsync:
    def run(self, **kwargs):
        return {"path": "sync", "kwargs": kwargs}


class ComponentWithNonCallableRunAsync:
    run_async = None

    def run(self, **kwargs):
        return {"path": "sync", "kwargs": kwargs}


class TestRunComponentAsync:
    @pytest.mark.asyncio
    async def test_awaits_run_async_when_available(self):
        component = ComponentWithRunAsync()
        result = await _execute_component_async(component, foo="bar", count=1)
        assert result == {"path": "async", "kwargs": {"foo": "bar", "count": 1}}

    @pytest.mark.asyncio
    async def test_falls_back_to_sync_run_when_no_run_async(self):
        component = ComponentWithoutRunAsync()
        result = await _execute_component_async(component, foo="bar", count=2)
        assert result == {"path": "sync", "kwargs": {"foo": "bar", "count": 2}}

    @pytest.mark.asyncio
    async def test_falls_back_to_sync_run_when_run_async_not_callable(self):
        component = ComponentWithNonCallableRunAsync()
        result = await _execute_component_async(component, foo="baz")
        assert result == {"path": "sync", "kwargs": {"foo": "baz"}}

    @pytest.mark.asyncio
    async def test_emits_debug_log_on_sync_fallback(self, caplog):
        component = ComponentWithoutRunAsync()
        with caplog.at_level(logging.DEBUG):
            await _execute_component_async(component)
        assert "does not implement 'run_async'" in caplog.text
        assert "ComponentWithoutRunAsync" in caplog.text

    @pytest.mark.asyncio
    async def test_contextvars_propagate_to_sync_run_in_thread(self):
        # Regression test: contextvars set in the calling async context (e.g. the active tracing span) must be
        # visible inside the sync `run` executed in a thread. `asyncio.to_thread` guarantees this by copying the
        # current context; a plain `loop.run_in_executor` would not.
        component = ComponentReadingContextVar()
        _test_context_var.set("propagated")
        result = await _execute_component_async(component)
        assert result == {"value": "propagated"}


class TestGatherTasksWithCancel:
    @pytest.mark.asyncio
    async def test_waits_for_running_siblings_to_finish_cleanup(self):
        ready = [asyncio.Event() for _ in range(3)]
        cleaned = []

        async def worker(index):
            ready[index].set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                cleaned.append(index)

        tasks = [asyncio.create_task(worker(index)) for index in range(3)]
        try:
            await asyncio.gather(*(event.wait() for event in ready))
            tasks[1].cancel()
            with pytest.raises(asyncio.CancelledError):
                await _gather_tasks_with_cancel(tasks)
            assert sorted(cleaned) == [0, 1, 2]
            assert all(task.done() for task in tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_cancels_siblings_when_one_task_is_cancelled(self):
        tasks = [asyncio.create_task(asyncio.sleep(60)) for _ in range(3)]
        tasks[1].cancel()

        with pytest.raises(asyncio.CancelledError):
            await _gather_tasks_with_cancel(tasks)

        assert all(task.cancelled() for task in tasks)
