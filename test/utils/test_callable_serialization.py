# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import functools
import inspect
import sys
import types

import httpx
import pytest

from haystack.components.generators.utils import print_streaming_chunk
from haystack.core.errors import DeserializationError, SerializationError
from haystack.core.serialization_security import _deserialization_context
from haystack.testing.callable_serialization.random_callable import callable_to_deserialize
from haystack.tools import tool
from haystack.utils import deserialize_callable, serialize_callable


def some_random_callable_for_testing(some_ignored_arg: str) -> None:
    pass


@tool
def sync_tool_for_testing(x: int) -> int:
    """A sync tool."""
    return x


@tool
async def async_tool_for_testing(x: int) -> int:
    """An async tool."""
    return x


class TestClass:
    @classmethod
    def class_method(cls):
        pass

    @staticmethod
    def static_method():
        pass

    def my_method(self):
        pass


def test_callable_serialization():
    result = serialize_callable(some_random_callable_for_testing)
    assert result == "test_callable_serialization.some_random_callable_for_testing"


def test_callable_serialization_non_local():
    # check our callable serialization
    result = serialize_callable(print_streaming_chunk)
    assert result == "haystack.components.generators.utils.print_streaming_chunk"

    # check serialization of another library's callable
    result = serialize_callable(httpx.get)
    assert result == "httpx.get"


def test_fully_qualified_import_deserialization():
    func = deserialize_callable("haystack.testing.callable_serialization.random_callable.callable_to_deserialize")

    assert func is callable_to_deserialize
    assert func("Hello") == "Hello, world!"


def test_callable_serialization_instance_methods_fail():
    with pytest.raises(SerializationError):
        serialize_callable(TestClass.my_method)

    instance = TestClass()
    with pytest.raises(SerializationError):
        serialize_callable(instance.my_method)


def test_lambda_serialization_fail():
    with pytest.raises(SerializationError):
        serialize_callable(lambda x: x)


def test_nested_function_serialization_fail():
    def my_fun():
        pass

    with pytest.raises(SerializationError):
        serialize_callable(my_fun)


def test_callable_deserialization():
    result = serialize_callable(some_random_callable_for_testing)
    fn = deserialize_callable(result)
    assert fn is some_random_callable_for_testing


def test_callable_deserialization_non_local():
    result = serialize_callable(httpx.get)
    fn = deserialize_callable(result)
    assert fn is httpx.get


def test_classmethod_serialization_deserialization():
    result = serialize_callable(TestClass.class_method)
    fn = deserialize_callable(result)
    assert fn == TestClass.class_method


def test_staticmethod_serialization_deserialization():
    result = serialize_callable(TestClass.static_method)
    fn = deserialize_callable(result)
    assert fn == TestClass.static_method


def test_deserialization_of_tool_decorated_function():
    # The @tool decorator replaces the module-level sync function with a Tool object;
    # deserialization should return the underlying sync function.
    fn = deserialize_callable("test_callable_serialization.sync_tool_for_testing")
    assert fn(x=5) == 5


def test_deserialization_of_tool_decorated_async_function():
    # The @tool decorator replaces the module-level async function with a Tool object that has
    # only `async_function` set; deserialization should return the underlying coroutine function.
    fn = deserialize_callable("test_callable_serialization.async_tool_for_testing")
    assert inspect.iscoroutinefunction(fn)


def test_callable_deserialization_errors():
    # module does not exist
    with pytest.raises(DeserializationError):
        deserialize_callable("nonexistent_module.function")

    # function does not exist
    with pytest.raises(DeserializationError):
        deserialize_callable("os.nonexistent_function")

    # attribute is not callable
    with pytest.raises(DeserializationError):
        deserialize_callable("os.name")


def test_serialize_callable_with_partial_raises_serialization_error() -> None:
    partial_function = functools.partial(some_random_callable_for_testing, "arg")
    with pytest.raises(SerializationError, match="partial"):
        serialize_callable(partial_function)


def test_deserialize_callable_allowlist_error_suggests_top_level_module(monkeypatch: pytest.MonkeyPatch) -> None:
    def search(query: str) -> str:
        return query

    class Helper:
        @staticmethod
        def run() -> str:
            return "ok"

    pkg = types.ModuleType("untrusted_pkg")
    tools_mod = types.ModuleType("untrusted_pkg.tools")
    tools_mod.search = search  # type: ignore[attr-defined]
    tools_mod.Helper = Helper  # type: ignore[attr-defined]
    pkg.tools = tools_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "untrusted_pkg", pkg)
    monkeypatch.setitem(sys.modules, "untrusted_pkg.tools", tools_mod)

    with pytest.raises(DeserializationError, match="module 'untrusted_pkg'") as exc_info:
        deserialize_callable("untrusted_pkg.tools.search")
    assert "untrusted_pkg.tools.search" not in str(exc_info.value)

    with pytest.raises(DeserializationError, match="module 'untrusted_pkg'") as exc_info:
        deserialize_callable("untrusted_pkg.tools.Helper.run")
    assert "untrusted_pkg.tools.Helper.run" not in str(exc_info.value)

    with _deserialization_context(allowed_modules=["untrusted_pkg"]):
        assert deserialize_callable("untrusted_pkg.tools.search") is search
        assert deserialize_callable("untrusted_pkg.tools.Helper.run") is Helper.run


def test_deserialize_callable_import_error_when_subprefix_allowed() -> None:
    with _deserialization_context(allowed_modules=["untrusted_pkg.missing"]):
        with pytest.raises(
            DeserializationError, match="Could not import 'untrusted_pkg.missing.func' as a module or callable."
        ):
            deserialize_callable("untrusted_pkg.missing.func")
