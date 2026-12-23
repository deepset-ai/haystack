# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import patch

import pytest

from haystack import Pipeline, component


@component
class LifecycleRecorder:
    """Records every lifecycle method called, so tests can assert which ones the pipeline picks."""

    def __init__(self):
        self.events = []

    def warm_up(self):
        self.events.append("warm_up")

    async def warm_up_async(self):
        self.events.append("warm_up_async")

    @component.output_types(value=int)
    def run(self):
        self.events.append("run")
        return {"value": 1}

    @component.output_types(value=int)
    async def run_async(self):
        self.events.append("run_async")
        return {"value": 1}

    def close(self):
        self.events.append("close")

    async def close_async(self):
        self.events.append("close_async")


@component
class SyncOnlyRecorder:
    """Implements only the synchronous warm_up and close, to exercise the async fallbacks."""

    def __init__(self):
        self.events = []

    def warm_up(self):
        self.events.append("warm_up")

    @component.output_types(value=int)
    def run(self):
        return {"value": 1}

    @component.output_types(value=int)
    async def run_async(self):
        return {"value": 1}

    def close(self):
        self.events.append("close")


@component
class BareComponent:
    """Implements no lifecycle method at all."""

    @component.output_types(value=int)
    def run(self):
        return {"value": 1}

    @component.output_types(value=int)
    async def run_async(self):
        return {"value": 1}


class LoopBoundAsyncClient:
    """Mimics a real async client (aiohttp): binds to the loop it is created on and refuses any other."""

    def __init__(self):
        self._loop = asyncio.get_running_loop()

    async def use(self):
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("async client used on a different event loop than the one it was created on")


@component
class AsyncClientComponent:
    """Creates a loop-bound async client in warm_up_async and uses it in run_async."""

    def __init__(self):
        self.client: LoopBoundAsyncClient | None = None

    async def warm_up_async(self):
        if self.client is None:
            self.client = LoopBoundAsyncClient()

    @component.output_types(value=int)
    async def run_async(self):
        assert self.client is not None
        await self.client.use()
        return {"value": 1}

    @component.output_types(value=int)
    def run(self):
        return {"value": 1}

    async def close_async(self):
        if self.client is not None:
            await self.client.use()
            self.client = None


async def test_run_async_uses_warm_up_async():
    """When a component implements warm_up_async, run_async uses it and does not also call its sync warm_up."""
    rec = LifecycleRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    await pipe.run_async({"rec": {}})
    assert "warm_up_async" in rec.events
    assert "warm_up" not in rec.events


async def test_warm_up_async_falls_back_to_sync_warm_up():
    """A component with only the sync warm_up is still warmed by run_async through that method."""
    rec = SyncOnlyRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    await pipe.run_async({"rec": {}})
    assert rec.events == ["warm_up"]


def test_sync_run_uses_sync_warm_up():
    """The sync run path warms components via the sync warm_up, never warm_up_async."""
    rec = LifecycleRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    pipe.run({"rec": {}})
    assert "warm_up" in rec.events
    assert "warm_up_async" not in rec.events


def test_pipeline_close_calls_sync_close_only():
    """Pipeline.close() calls each component's sync close, never close_async."""
    rec = LifecycleRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    pipe.close()
    assert "close" in rec.events
    assert "close_async" not in rec.events


async def test_pipeline_close_async_calls_async_close_only():
    """When a component implements close_async, Pipeline.close_async() uses it and does not also call its sync close."""
    rec = LifecycleRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    await pipe.close_async()
    assert "close_async" in rec.events
    assert "close" not in rec.events


async def test_close_async_falls_back_to_sync_close():
    """A component with only the sync close is still released by close_async through that method."""
    rec = SyncOnlyRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    await pipe.close_async()
    assert rec.events == ["close"]


async def test_run_does_not_auto_close():
    """Running a pipeline (sync or async) never closes components; closing is always explicit."""
    rec = LifecycleRecorder()
    pipe = Pipeline()
    pipe.add_component("rec", rec)
    pipe.run({"rec": {}})
    await pipe.run_async({"rec": {}})
    assert "close" not in rec.events
    assert "close_async" not in rec.events


async def test_lifecycle_methods_are_optional():
    """A component without lifecycle methods works: every call is hasattr-guarded and skipped."""
    pipe = Pipeline()
    pipe.add_component("bare", BareComponent())
    await pipe.warm_up_async()
    pipe.close()
    await pipe.close_async()
    await pipe.run_async({"bare": {}})


def test_loop_bound_client_rejects_other_loop():
    """The fake client raises when used from a different loop.

    This ensures the affinity test below enforces loop binding.
    """

    async def _make_loop_bound_client():
        return LoopBoundAsyncClient()

    client = asyncio.run(_make_loop_bound_client())
    with pytest.raises(RuntimeError):
        asyncio.run(client.use())


async def test_async_client_bound_to_run_loop():
    """warm_up_async creates the async client on the loop run_async uses, so it stays usable there."""
    pipe = Pipeline()
    pipe.add_component("client_component", AsyncClientComponent())
    await pipe.warm_up_async()
    # Would raise if warm_up_async had bound the client to a different loop than run_async
    await pipe.run_async({"client_component": {}})


async def test_close_async_releases_live_client_after_a_loop_mismatch():
    earlier = AsyncClientComponent()
    later = AsyncClientComponent()
    # Bind the first client to a loop that closes before pipeline shutdown (issue #13699).
    await asyncio.to_thread(asyncio.run, earlier.warm_up_async())
    pipe = Pipeline()
    pipe.add_component("earlier", earlier)
    pipe.add_component("later", later)
    await pipe.warm_up_async()
    assert later.client is not None

    with pytest.raises(RuntimeError, match="different event loop") as exc_info:
        await pipe.close_async()

    assert exc_info.value.__notes__ == ["Failed to close pipeline component 'earlier'."]
    assert later.client is None


@component
class _ClosingFails:
    def __init__(self, error: BaseException):
        self.error = error

    @component.output_types(v=str)
    def run(self):
        return {"v": "bad"}

    def close(self):
        raise self.error

    async def close_async(self):
        raise self.error


@component
class _ClosingSucceeds:
    def __init__(self):
        self.closed = False

    @component.output_types(v=str)
    def run(self):
        return {"v": "good"}

    def close(self):
        self.closed = True

    async def close_async(self):
        self.closed = True


def test_close_continues_after_a_component_error():
    pipeline = Pipeline()
    error = RuntimeError("close failed")
    error.add_note("Client details")
    good = _ClosingSucceeds()
    pipeline.add_component("bad", _ClosingFails(error))
    pipeline.add_component("good", good)

    with pytest.raises(RuntimeError, match="close failed") as exc_info:
        pipeline.close()

    assert exc_info.value is error
    assert str(error) == "close failed"
    assert error.__notes__ == ["Client details", "Failed to close pipeline component 'bad'."]
    assert good.closed


def test_close_preserves_the_original_error_if_adding_a_note_fails():
    pipeline = Pipeline()
    error = RuntimeError("close failed")
    good = _ClosingSucceeds()
    pipeline.add_component("bad", _ClosingFails(error))
    pipeline.add_component("good", good)

    with patch.object(error, "add_note", side_effect=TypeError("notes unsupported")):
        with pytest.raises(RuntimeError, match="close failed") as exc_info:
            pipeline.close()

    assert exc_info.value is error
    assert good.closed


@pytest.mark.parametrize(
    ("component_cls", "close_method"), [(LifecycleRecorder, "close_async"), (SyncOnlyRecorder, "close")]
)
async def test_close_async_continues_after_a_component_error(component_cls, close_method):
    pipeline = Pipeline()
    error = RuntimeError("close failed")
    bad = component_cls()
    good = LifecycleRecorder()
    pipeline.add_component("bad", bad)
    pipeline.add_component("good", good)

    with patch.object(bad, close_method, side_effect=error) as close:
        with pytest.raises(RuntimeError, match="close failed") as exc_info:
            await pipeline.close_async()

    close.assert_called_once_with()
    assert bad.events == []  # A failed close_async must not trigger a retry via close.
    assert exc_info.value is error
    assert error.__notes__ == ["Failed to close pipeline component 'bad'."]
    assert good.events == ["close_async"]


@pytest.mark.parametrize("use_async", [False, True], ids=["close", "close_async"])
async def test_close_raises_an_exception_group_when_several_components_fail(use_async):
    pipeline = Pipeline()
    first = RuntimeError("close failed")
    second = ValueError("close failed")
    good = LifecycleRecorder()
    pipeline.add_component("bad1", _ClosingFails(first))
    pipeline.add_component("good", good)
    pipeline.add_component("bad2", _ClosingFails(second))

    with pytest.raises(ExceptionGroup, match="Failed to close one or more pipeline components") as exc_info:
        if use_async:
            await pipeline.close_async()
        else:
            pipeline.close()

    assert exc_info.value.exceptions == (first, second)
    assert first.__notes__ == ["Failed to close pipeline component 'bad1'."]
    assert second.__notes__ == ["Failed to close pipeline component 'bad2'."]
    assert good.events == ["close_async" if use_async else "close"]


async def test_close_async_propagates_cancellation_immediately_after_an_error():
    pipeline = Pipeline()
    cancellation = asyncio.CancelledError("cancelled")
    later = LifecycleRecorder()
    pipeline.add_component("bad", _ClosingFails(RuntimeError("close failed")))
    pipeline.add_component("cancel", _ClosingFails(cancellation))
    pipeline.add_component("later", later)

    with pytest.raises(asyncio.CancelledError, match="cancelled") as exc_info:
        await pipeline.close_async()

    assert exc_info.value is cancellation
    assert not hasattr(cancellation, "__notes__")
    assert later.events == []
