# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from typing import Any

import pytest

from haystack.core.component import Component, InputSocket, OutputSocket, component
from haystack.core.component.component import _hook_component_init
from haystack.core.component.types import GreedyVariadic, Variadic
from haystack.core.errors import ComponentError
from haystack.core.pipeline import Pipeline
from test.core.component.future_annotations_components import (
    AsyncVariadicUsingFutureAnnotations,
    GreedyVariadicUsingFutureAnnotations,
    VariadicUsingFutureAnnotations,
)


def test_correct_declaration():
    @component
    class MockComponent:
        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, data):
            return cls()

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    # Verifies also instantiation works with no issues
    assert MockComponent()
    assert component.registry["test_component.MockComponent"] == MockComponent
    assert isinstance(MockComponent(), Component)
    assert MockComponent().__haystack_supports_async__ is False  # type: ignore[attr-defined]


def test_correct_declaration_with_async():
    @component
    class MockComponent:
        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, data):
            return cls()

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

        @component.output_types(output_value=int)
        async def run_async(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    # Verifies also instantiation works with no issues
    assert MockComponent()
    assert component.registry["test_component.MockComponent"] == MockComponent
    assert isinstance(MockComponent(), Component)
    assert MockComponent().__haystack_supports_async__ is True  # type: ignore[attr-defined]


def test_correct_declaration_with_additional_readonly_property():
    @component
    class MockComponent:
        @property
        def store(self):
            return "test_store"

        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, data):
            return cls()

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    # Verifies that instantiation works with no issues
    assert MockComponent()
    assert component.registry["test_component.MockComponent"] == MockComponent
    assert MockComponent().store == "test_store"


def test_correct_declaration_with_additional_writable_property():
    @component
    class MockComponent:
        @property
        def store(self):
            return "test_store"

        @store.setter
        def store(self, value):
            self._store = value

        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, data):
            return cls()

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    # Verifies that instantiation works with no issues
    assert component.registry["test_component.MockComponent"] == MockComponent
    comp = MockComponent()
    comp.store = "test_store"
    assert comp.store == "test_store"


def test_missing_run():
    with pytest.raises(ComponentError, match=r"must have a 'run\(\)' method"):

        @component
        class MockComponent:  # type: ignore[type-var]
            def another_method(self, input_value: int) -> dict[str, int]:
                return {"output_value": input_value}


def test_async_run_not_async():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        def run_async(self, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=r"must be a coroutine"):
        _ = MockComponent()


def test_async_run_not_coroutine():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        async def run_async(self, value: int) -> dict[str, int]:  # type: ignore[misc]
            yield {"value": 1}

    with pytest.raises(ComponentError, match=r"must be a coroutine"):
        _ = MockComponent()


def test_parameters_mismatch_run_and_async_run():
    err_msg = r"Parameters of 'run' and 'run_async' methods must be the same"

    @component
    class MockComponentMismatchingInputTypes:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        async def run_async(self, value: str) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=err_msg):
        _ = MockComponentMismatchingInputTypes()

    @component
    class MockComponentMismatchingInputs:
        @component.output_types(value=int)
        def run(self, value: int, **kwargs: Any) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        async def run_async(self, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=err_msg):
        _ = MockComponentMismatchingInputs()

    @component
    class MockComponentMismatchingInputOrder:
        @component.output_types(value=int)
        def run(self, value: int, another: str) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        async def run_async(self, another: str, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=err_msg):
        _ = MockComponentMismatchingInputOrder()


def test_set_input_types():
    @component
    class MockComponent:
        def __init__(self, flag: bool):
            component.set_input_types(self, value=Any)
            if flag:
                component.set_input_type(self, name="another", type=str)

        @component.output_types(value=int)
        def run(self, **kwargs):
            return {"value": 1}

    comp = MockComponent(False)
    assert comp.__haystack_input__._sockets_dict == {"value": InputSocket("value", Any)}  # type: ignore[attr-defined]
    assert comp.run() == {"value": 1}

    comp = MockComponent(True)
    assert comp.__haystack_input__._sockets_dict == {  # type: ignore[attr-defined]
        "value": InputSocket("value", Any),
        "another": InputSocket("another", str),
    }
    assert comp.run() == {"value": 1}


def test_set_input_types_no_kwarg():
    @component
    class MockComponent:
        def __init__(self, flag: bool):
            if flag:
                component.set_input_type(self, name="another", type=str)
            else:
                component.set_input_types(self, value=Any)

        @component.output_types(value=int)
        def run(self, fini: bool) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=r"doesn't have a kwargs parameter"):
        _ = MockComponent(False)

    with pytest.raises(ComponentError, match=r"doesn't have a kwargs parameter"):
        _ = MockComponent(True)


def test_set_input_types_overrides_run():
    @component
    class MockComponent:
        def __init__(self, state: bool):
            if state:
                component.set_input_type(self, name="fini", type=str)
            else:
                component.set_input_types(self, fini=Any)

        @component.output_types(value=int)
        def run(self, fini: bool, **kwargs: Any) -> dict[str, int]:
            return {"value": 1}

    err_msg = "cannot override the parameters of the 'run' method"
    with pytest.raises(ComponentError, match=err_msg):
        _ = MockComponent(False)

    with pytest.raises(ComponentError, match=err_msg):
        _ = MockComponent(True)


def test_set_input_types_postponed_annotations():
    # The component HelloUsingFutureAnnotations must live in a different module than the one where the test is defined,
    # so we can properly set up postponed evaluation of annotations using `from __future__ import annotations`.
    # For this reason, we define it in haystack.testing.sample_components.future_annotations and import it here.
    from haystack.testing.sample_components import HelloUsingFutureAnnotations

    assert HelloUsingFutureAnnotations().__haystack_input__._sockets_dict == {"word": InputSocket("word", str)}  # type: ignore[attr-defined]


def test_set_input_types_postponed_annotations_variadic():
    variadic = VariadicUsingFutureAnnotations()
    variadic_sockets = variadic.__haystack_input__._sockets_dict  # type: ignore[attr-defined]
    assert variadic_sockets == {"items": InputSocket("items", Variadic[int])}
    assert variadic_sockets["items"].type is int
    assert variadic_sockets["items"].is_lazy_variadic is True
    assert variadic_sockets["items"].is_greedy is False
    assert variadic_sockets["items"].is_variadic is True

    greedy = GreedyVariadicUsingFutureAnnotations()
    greedy_sockets = greedy.__haystack_input__._sockets_dict  # type: ignore[attr-defined]
    assert greedy_sockets == {"items": InputSocket("items", GreedyVariadic[int])}
    assert greedy_sockets["items"].type is int
    assert greedy_sockets["items"].is_lazy_variadic is False
    assert greedy_sockets["items"].is_greedy is True
    assert greedy_sockets["items"].is_variadic is True

    async_variadic = AsyncVariadicUsingFutureAnnotations()
    assert async_variadic.__haystack_input__._sockets_dict == {  # type: ignore[attr-defined]
        "items": InputSocket("items", Variadic[int])
    }


def test_variadic_postponed_annotations_in_pipeline():
    @component
    class IntProducer:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": value}

    variadic_pipe = Pipeline()
    variadic_pipe.add_component("p1", IntProducer())
    variadic_pipe.add_component("p2", IntProducer())
    variadic_pipe.add_component("collector", VariadicUsingFutureAnnotations())
    variadic_pipe.connect("p1.value", "collector.items")
    variadic_pipe.connect("p2.value", "collector.items")
    variadic_result = variadic_pipe.run({"p1": {"value": 1}, "p2": {"value": 2}})
    assert variadic_result == {"collector": {"total": 3}}

    greedy_pipe = Pipeline()
    greedy_pipe.add_component("p1", IntProducer())
    greedy_pipe.add_component("collector", GreedyVariadicUsingFutureAnnotations())
    greedy_pipe.connect("p1.value", "collector.items")
    greedy_result = greedy_pipe.run({"p1": {"value": 7}})
    assert greedy_result == {"collector": {"items": [7]}}


def test_set_output_types():
    @component
    class MockComponent:
        def __init__(self):
            component.set_output_types(self, value=int)

        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, data):
            return cls()

        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

    comp = MockComponent()
    assert comp.__haystack_output__._sockets_dict == {"value": OutputSocket("value", int)}  # type: ignore[attr-defined]


def test_output_types_decorator_with_compatible_type():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        def to_dict(self) -> dict:
            return {}

        @classmethod
        def from_dict(cls, data: dict) -> "MockComponent":
            return cls()

    comp = MockComponent()
    assert comp.__haystack_output__._sockets_dict == {"value": OutputSocket("value", int)}  # type: ignore[attr-defined]


def test_output_types_decorator_wrong_method():
    with pytest.raises(ComponentError):

        @component
        class MockComponent:
            def run(self, value: int) -> dict[str, int]:
                return {"value": 1}

            @component.output_types(value=int)
            def to_dict(self):
                return {}

            @classmethod
            def from_dict(cls, data):
                return cls()


def test_output_types_decorator_and_set_output_types():
    @component
    class MockComponent:
        def __init__(self) -> None:
            component.set_output_types(self, value=int)

        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match="Cannot call `set_output_types`"):
        _ = MockComponent()


def test_output_types_decorator_and_set_output_types_async():
    @component
    class MockComponent:
        def __init__(self) -> None:
            component.set_output_types(self, value=int)

        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        @component.output_types(value=int)
        async def run_async(self, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match="Cannot call `set_output_types`"):
        _ = MockComponent()


def test_output_types_decorator_mismatch_run_async_run():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, str]:
            return {"value": "1"}

        @component.output_types(value=str)
        async def run_async(self, value: int) -> dict[str, str]:
            return {"value": "1"}

    with pytest.raises(ComponentError, match=r"Output type specifications .* must be the same"):
        _ = MockComponent()


def test_output_types_decorator_missing_async_run():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        async def run_async(self, value: int) -> dict[str, int]:
            return {"value": 1}

    with pytest.raises(ComponentError, match=r"Output type specifications .* must be the same"):
        _ = MockComponent()


def test_component_decorator_set_it_as_component():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int) -> dict[str, int]:
            return {"value": 1}

        def to_dict(self) -> dict:
            return {}

        @classmethod
        def from_dict(cls, data: dict) -> "MockComponent":
            return cls()

    comp = MockComponent()
    assert isinstance(comp, Component)


def test_input_has_default_value():
    @component
    class MockComponent:
        @component.output_types(value=int)
        def run(self, value: int = 42) -> dict[str, int]:
            return {"value": value}

    comp = MockComponent()
    assert comp.__haystack_input__._sockets_dict["value"].default_value == 42  # type: ignore[attr-defined]
    assert not comp.__haystack_input__._sockets_dict["value"].is_mandatory  # type: ignore[attr-defined]


def test_keyword_only_args():
    @component
    class MockComponent:
        def __init__(self):
            component.set_output_types(self, value=int)

        def run(self, *, arg: int) -> dict[str, int]:
            return {"value": arg}

    comp = MockComponent()
    component_inputs = {
        name: {"type": socket.type}
        for name, socket in comp.__haystack_input__._sockets_dict.items()  # type: ignore[attr-defined]
    }
    assert component_inputs == {"arg": {"type": int}}


def test_repr():
    @component
    class MockComponent:
        def __init__(self):
            component.set_output_types(self, value=int)

        def run(self, value: int) -> dict[str, int]:
            return {"value": value}

    comp = MockComponent()
    assert repr(comp) == f"{object.__repr__(comp)}\nInputs:\n  - value: int\nOutputs:\n  - value: int"


def test_repr_added_to_pipeline():
    @component
    class MockComponent:
        def __init__(self):
            component.set_output_types(self, value=int)

        def run(self, value: int) -> dict[str, int]:
            return {"value": value}

    pipe = Pipeline()
    comp = MockComponent()
    pipe.add_component("my_component", comp)
    assert repr(comp) == f"{object.__repr__(comp)}\nmy_component\nInputs:\n  - value: int\nOutputs:\n  - value: int"


def test_pre_init_hooking():
    @component
    class MockComponent:
        def __init__(self, pos_arg1, pos_arg2, pos_arg3=None, *, kwarg1=1, kwarg2="string"):
            self.pos_arg1 = pos_arg1
            self.pos_arg2 = pos_arg2
            self.pos_arg3 = pos_arg3
            self.kwarg1 = kwarg1
            self.kwarg2 = kwarg2

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    def pre_init_hook(component_class, init_params, expected_params):
        assert component_class == MockComponent
        assert init_params == expected_params

    def pre_init_hook_modify(component_class, init_params, expected_params):
        assert component_class == MockComponent
        assert init_params == expected_params

        init_params["pos_arg1"] = 2
        init_params["pos_arg2"] = 0
        init_params["pos_arg3"] = "modified"
        init_params["kwarg2"] = "modified string"

    with _hook_component_init(partial(pre_init_hook, expected_params={"pos_arg1": 1, "pos_arg2": 2, "kwarg1": None})):
        _ = MockComponent(1, 2, kwarg1=None)

    with _hook_component_init(partial(pre_init_hook, expected_params={"pos_arg1": 1, "pos_arg2": 2, "pos_arg3": 0.01})):
        _ = MockComponent(pos_arg1=1, pos_arg2=2, pos_arg3=0.01)

    with _hook_component_init(
        partial(pre_init_hook_modify, expected_params={"pos_arg1": 0, "pos_arg2": 1, "pos_arg3": 0.01, "kwarg1": 0})
    ):
        c = MockComponent(0, 1, pos_arg3=0.01, kwarg1=0)

        assert c.pos_arg1 == 2
        assert c.pos_arg2 == 0
        assert c.pos_arg3 == "modified"
        assert c.kwarg1 == 0
        assert c.kwarg2 == "modified string"


def test_pre_init_hooking_variadic_positional_args():
    @component
    class MockComponent:
        def __init__(self, *args, kwarg1=1, kwarg2="string"):
            self.args = args
            self.kwarg1 = kwarg1
            self.kwarg2 = kwarg2

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    def pre_init_hook(component_class, init_params, expected_params):
        assert component_class == MockComponent
        assert init_params == expected_params

    c = MockComponent(1, 2, 3, kwarg1=None)
    assert c.args == (1, 2, 3)
    assert c.kwarg1 is None
    assert c.kwarg2 == "string"

    with (
        pytest.raises(ComponentError),
        _hook_component_init(partial(pre_init_hook, expected_params={"args": (1, 2), "kwarg1": None})),
    ):
        _ = MockComponent(1, 2, kwarg1=None)


def test_pre_init_hooking_variadic_kwargs():
    @component
    class MockComponent:
        def __init__(self, pos_arg1, pos_arg2=None, **kwargs):
            self.pos_arg1 = pos_arg1
            self.pos_arg2 = pos_arg2
            self.kwargs = kwargs

        @component.output_types(output_value=int)
        def run(self, input_value: int) -> dict[str, int]:
            return {"output_value": input_value}

    def pre_init_hook(component_class, init_params, expected_params):
        assert component_class == MockComponent
        assert init_params == expected_params

    with _hook_component_init(
        partial(pre_init_hook, expected_params={"pos_arg1": 1, "kwarg1": None, "kwarg2": 10, "kwarg3": "string"})
    ):
        c = MockComponent(1, kwarg1=None, kwarg2=10, kwarg3="string")
        assert c.pos_arg1 == 1
        assert c.pos_arg2 is None
        assert c.kwargs == {"kwarg1": None, "kwarg2": 10, "kwarg3": "string"}

    def pre_init_hook_modify(component_class, init_params, expected_params):
        assert component_class == MockComponent
        assert init_params == expected_params

        init_params["pos_arg1"] = 2
        init_params["pos_arg2"] = 0
        init_params["some_kwarg"] = "modified string"

    with _hook_component_init(
        partial(
            pre_init_hook_modify,
            expected_params={"pos_arg1": 0, "pos_arg2": 1, "kwarg1": 999, "some_kwarg": "some_value"},
        )
    ):
        c = MockComponent(0, 1, kwarg1=999, some_kwarg="some_value")

        assert c.pos_arg1 == 2
        assert c.pos_arg2 == 0
        assert c.kwargs == {"kwarg1": 999, "some_kwarg": "modified string"}
