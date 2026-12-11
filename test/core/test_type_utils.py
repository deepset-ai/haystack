# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from collections.abc import Callable as ABCCallable
from enum import Enum
from functools import partial
from inspect import Parameter
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Concatenate,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    ParamSpec,
    Sequence,
    Set,
    Tuple,
    Union,
)

import pytest

from haystack.core.component.types import Variadic
from haystack.core.type_utils import (
    _STRATEGY_PRIORITY,
    ConversionStrategy,
    _chat_message_to_str,
    _contains_type,
    _convert_value,
    _get_first_item,
    _resolve_parameter_types,
    _type_name,
    _types_are_compatible,
)
from haystack.dataclasses import ByteStream, ChatMessage, Document, GeneratedAnswer
from test.core.future_annotations_functions import retrieve


class Class1:
    pass


class Class2:
    pass


class Class3(Class1):
    pass


class Enum1(Enum):
    TEST1 = Class1
    TEST2 = Class2


# Basic type groups
primitive_types = [bool, bytes, dict, float, int, list, str, Path]
class_types = [Class1, Class3]
container_types = [
    # haystack
    Variadic[int],
    # typing
    Dict[str, int],
    Dict[str, Class1],
    Iterable[int],
    List[int],
    List[Class1],
    Mapping[str, Dict[str, int]],
    Set[str],
    Sequence[bool],
    Tuple[int],
    # builtins
    dict[str, int],
    dict[str, Class1],
    list[int],
    list[Class1],
    set[str],
    tuple[int],
]
nested_container_types = [
    # typing
    List[Set[Sequence[bool]]],
    List[Set[Sequence[Class1]]],
    Dict[str, Mapping[str, Dict[str, int]]],
    Dict[str, Mapping[str, Dict[str, Class1]]],
    Tuple[(Optional[Literal["a", "b", "c"]], Union[(Path, Dict[(int, Class1)])])],
    # builtins
    list[set[Sequence[bool]]],
    list[set[Sequence[Class1]]],
    dict[str, Mapping[str, dict[str, int]]],
    dict[str, Mapping[str, dict[str, Class1]]],
    tuple[(Optional[Literal["a", "b", "c"]], Union[(Path, dict[(int, Class1)])])],
]
literals = [Literal["a", "b", "c"], Literal[Enum1.TEST1]]
haystack_types = [ByteStream, ChatMessage, Document, GeneratedAnswer]
extras = [Union[int, str], int | str]
pep604_optional_types = [int | None, str | None]


def generate_id(sender, receiver):
    """Generate readable test case IDs."""
    return f"{_type_name(sender)}-to-{_type_name(receiver)}"


def generate_symmetric_cases():
    """Generate symmetric test cases where sender and receiver types are the same."""
    return [
        pytest.param(t, t, id=generate_id(t, t))
        for t in (
            primitive_types
            + class_types
            + container_types
            + literals
            + haystack_types
            + nested_container_types
            + extras
            + pep604_optional_types
        )
    ]


def generate_strict_asymmetric_cases():
    """Generate asymmetric test cases with different sender and receiver types."""
    cases = []

    # Primitives: Optional, Union, Any
    for t in (
        primitive_types + class_types + container_types + literals + haystack_types + nested_container_types + extras
    ):
        cases.append(pytest.param(t, Optional[t], id=generate_id(t, Optional[t])))
        cases.append(pytest.param(t, Union[t, complex], id=generate_id(t, Union[t, complex])))
        cases.append(pytest.param(t, Any, id=generate_id(t, Any)))
        cases.append(pytest.param(t, t | None, id=generate_id(t, t | None)))  # type: ignore[operator]
        cases.append(pytest.param(t, t | complex, id=generate_id(t, t | complex)))

    # Classes: Optional, Union, Any
    for cls in class_types:
        cases.append(pytest.param(cls, Optional[cls], id=generate_id(cls, Optional[cls])))
        cases.append(pytest.param(cls, Union[cls, complex], id=generate_id(cls, Union[cls, complex])))
        cases.append(pytest.param(cls, Any, id=generate_id(cls, Any)))
        cases.append(pytest.param(cls, cls | None, id=generate_id(cls, cls | None)))
        cases.append(pytest.param(cls, cls | complex, id=generate_id(cls, cls | complex)))

    # Subclass → Superclass
    cases.extend(
        [
            # Subclass → Superclass
            pytest.param(Class3, Class1, id=generate_id(Class3, Class1)),
            # Subclass → Union of Superclass and other type
            pytest.param(Class3, Union[int, Class1], id=generate_id(Class3, Union[int, Class1])),
            pytest.param(Class3, int | Class1, id=generate_id(Class3, int | Class1)),
            # List of Class3 → List of Class1
            pytest.param(List[Class3], List[Class1], id=generate_id(List[Class3], List[Class1])),
            pytest.param(list[Class3], list[Class1], id=generate_id(list[Class3], list[Class1])),
            pytest.param(list[Class3], List[Class1], id=generate_id(list[Class3], List[Class1])),
            # Dict of subclass → Dict of superclass
            pytest.param(Dict[str, Class3], Dict[str, Class1], id=generate_id(Dict[str, Class3], Dict[str, Class1])),
            pytest.param(dict[str, Class3], dict[str, Class1], id=generate_id(dict[str, Class3], dict[str, Class1])),
            pytest.param(dict[str, Class3], Dict[str, Class1], id=generate_id(dict[str, Class3], Dict[str, Class1])),
        ]
    )

    # Containers: Optional, Union, and Any compatibility
    for container in container_types:
        cases.append(pytest.param(container, Optional[container], id=generate_id(container, Optional[container])))
        cases.append(pytest.param(container, Union[container, int], id=generate_id(container, Union[container, int])))
        cases.append(pytest.param(container, Any, id=generate_id(container, Any)))
        cases.append(
            pytest.param(container, container | None, id=generate_id(container, container | None))  # type: ignore[operator]
        )
        cases.append(pytest.param(container, container | int, id=generate_id(container, container | int)))

    # Extra cases
    cases.extend(
        [
            pytest.param(bool, int, id="different-primitives"),
            pytest.param((Literal["a", "b"]), (Literal["a", "b", "c"]), id="sending-subset-literal"),
            pytest.param((Literal["b", "c"]), (Literal["a", "b", "c"]), id="sending-non-prefix-subset-literal"),
            pytest.param(Literal["a", "b"], str, id="string-literal-to-str"),
            pytest.param(Literal[1, 2], int, id="int-literal-to-int"),
            pytest.param(Literal[Enum1.TEST1], Enum1, id="enum-literal-to-enum"),
            pytest.param(Literal["a"], str | None, id="string-literal-to-optional-str-pep604"),
            pytest.param(Literal["a"], Optional[str], id="string-literal-to-optional-str"),
            pytest.param(Literal[1, "a"], Union[int, str], id="mixed-literal-to-typing-union-of-value-types"),
            pytest.param(Literal[None], str | None, id="none-literal-to-optional-str"),
            pytest.param(Literal[1, "a"], int | str, id="mixed-literal-to-union-of-value-types"),
            pytest.param(Literal["a", 1], Literal["a"] | int, id="mixed-literal-to-union-of-literal-and-type"),
            pytest.param(list[Literal["a"]], list[str], id="list-of-string-literal-to-list-of-str"),
            pytest.param((Optional[str]), (Union[int, str, None]), id="union-to-superset-union-in-other-order"),
            pytest.param(str | None, str | int | None, id="union-to-superset-union-in-other-order-pep604"),
            pytest.param(
                list[Path | ByteStream],
                list[str | Path | ByteStream],
                id="list-of-union-to-list-of-superset-union-pep604",
            ),
            pytest.param(int, int | str, id="primitive-to-union-pep604"),
            pytest.param(str, str | int | float, id="primitive-to-multi-union-pep604"),
        ]
    )

    # typing Extra container cases
    cases.extend(
        [
            pytest.param((List[int]), (List[Any]), id="list-of-primitive-to-list-of-any"),
            pytest.param((List[Class1]), (List[Any]), id="list-of-classes-to-list-of-any"),
            pytest.param(
                (List[Set[Sequence[bool]]]),
                (List[Set[Sequence[Any]]]),
                id="nested-sequences-of-primitives-to-nested-sequences-of-any",
            ),
            pytest.param(
                (List[Set[Sequence[Class3]]]),
                (List[Set[Sequence[Class1]]]),
                id="nested-sequences-of-subclasses-to-nested-sequences-of-classes",
            ),
            pytest.param(
                (List[Set[Sequence[Class1]]]),
                (List[Set[Sequence[Any]]]),
                id="nested-sequences-of-classes-to-nested-sequences-of-any",
            ),
            pytest.param((Dict[(str, int)]), (Dict[(Any, int)]), id="dict-of-primitives-to-dict-of-any-keys"),
            pytest.param((Dict[(str, int)]), (Dict[(str, Any)]), id="dict-of-primitives-to-dict-of-any-values"),
            pytest.param((Dict[(str, int)]), (Dict[(Any, Any)]), id="dict-of-primitives-to-dict-of-any-key-and-values"),
            pytest.param((Dict[(str, Class3)]), (Dict[(str, Class1)]), id="dict-of-subclasses-to-dict-of-classes"),
            pytest.param((Dict[(str, Class1)]), (Dict[(Any, Class1)]), id="dict-of-classes-to-dict-of-any-keys"),
            pytest.param((Dict[(str, Class1)]), (Dict[(str, Any)]), id="dict-of-classes-to-dict-of-any-values"),
            pytest.param((Dict[(str, Class1)]), (Dict[(Any, Any)]), id="dict-of-classes-to-dict-of-any-key-and-values"),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
                (Dict[(str, Mapping[(str, Dict[(Any, int)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-keys",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
                (Dict[(str, Mapping[(Any, Dict[(str, int)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-higher-level-any-keys",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
                (Dict[(str, Mapping[(str, Dict[(str, Any)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-values",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
                (Dict[(str, Mapping[(Any, Dict[(Any, Any)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-keys-and-values",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, Class3)])])]),
                (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
                id="nested-mapping-of-subclasses-to-nested-mapping-of-classes",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
                (Dict[(str, Mapping[(str, Dict[(Any, Class1)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-keys",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
                (Dict[(str, Mapping[(Any, Dict[(str, Class1)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-higher-level-any-keys",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
                (Dict[(str, Mapping[(str, Dict[(str, Any)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-values",
            ),
            pytest.param(
                (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
                (Dict[(str, Mapping[(Any, Dict[(Any, Any)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-keys-and-values",
            ),
            pytest.param(
                (Tuple[Literal["a", "b", "c"], Union[(Path, Dict[(int, Class1)])]]),
                (Tuple[Optional[Literal["a", "b", "c"]], Union[(Path, Dict[(int, Class1)])]]),
                id="deeply-nested-complex-type",
            ),
        ]
    )

    # builtins Extra container cases
    cases.extend(
        [
            pytest.param((list[int]), (list[Any]), id="list-of-primitive-to-list-of-any"),
            pytest.param((list[Class1]), (list[Any]), id="list-of-classes-to-list-of-any"),
            pytest.param(
                (list[set[Sequence[bool]]]),
                (list[set[Sequence[Any]]]),
                id="nested-sequences-of-primitives-to-nested-sequences-of-any",
            ),
            pytest.param(
                (list[set[Sequence[Class3]]]),
                (list[set[Sequence[Class1]]]),
                id="nested-sequences-of-subclasses-to-nested-sequences-of-classes",
            ),
            pytest.param(
                (list[set[Sequence[Class1]]]),
                (list[set[Sequence[Any]]]),
                id="nested-sequences-of-classes-to-nested-sequences-of-any",
            ),
            pytest.param((dict[(str, int)]), (dict[(Any, int)]), id="dict-of-primitives-to-dict-of-any-keys"),
            pytest.param((dict[(str, int)]), (dict[(str, Any)]), id="dict-of-primitives-to-dict-of-any-values"),
            pytest.param((dict[(str, int)]), (dict[(Any, Any)]), id="dict-of-primitives-to-dict-of-any-key-and-values"),
            pytest.param((dict[(str, Class3)]), (dict[(str, Class1)]), id="dict-of-subclasses-to-dict-of-classes"),
            pytest.param((dict[(str, Class1)]), (dict[(Any, Class1)]), id="dict-of-classes-to-dict-of-any-keys"),
            pytest.param((dict[(str, Class1)]), (dict[(str, Any)]), id="dict-of-classes-to-dict-of-any-values"),
            pytest.param((dict[(str, Class1)]), (dict[(Any, Any)]), id="dict-of-classes-to-dict-of-any-key-and-values"),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, int)])])]),
                (dict[(str, Mapping[(str, dict[(Any, int)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-keys",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, int)])])]),
                (dict[(str, Mapping[(Any, dict[(str, int)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-higher-level-any-keys",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, int)])])]),
                (dict[(str, Mapping[(str, dict[(str, Any)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-values",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, int)])])]),
                (dict[(str, Mapping[(Any, dict[(Any, Any)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-keys-and-values",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, Class3)])])]),
                (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
                id="nested-mapping-of-subclasses-to-nested-mapping-of-classes",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
                (dict[(str, Mapping[(str, dict[(Any, Class1)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-keys",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
                (dict[(str, Mapping[(Any, dict[(str, Class1)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-higher-level-any-keys",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
                (dict[(str, Mapping[(str, dict[(str, Any)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-values",
            ),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
                (dict[(str, Mapping[(Any, dict[(Any, Any)])])]),
                id="nested-mapping-of-classes-to-nested-mapping-of-any-keys-and-values",
            ),
            pytest.param(
                (tuple[Literal["a", "b", "c"], Union[(Path, dict[(int, Class1)])]]),
                (tuple[Optional[Literal["a", "b", "c"]], Union[(Path, dict[(int, Class1)])]]),
                id="deeply-nested-complex-type",
            ),
        ]
    )

    # mixing typing and builtins extra container cases
    cases.extend(
        [
            pytest.param((list[int]), (List[Any]), id="list-of-primitive-to-list-of-any"),
            pytest.param((list[Class1]), (List[Any]), id="list-of-classes-to-list-of-any"),
            pytest.param(
                (list[set[Sequence[bool]]]),
                (List[Set[Sequence[Any]]]),
                id="nested-sequences-of-primitives-to-nested-sequences-of-any",
            ),
            pytest.param((dict[(str, int)]), (Dict[(Any, int)]), id="dict-of-primitives-to-dict-of-any-keys"),
            pytest.param(
                (dict[(str, Mapping[(str, dict[(str, int)])])]),
                (Dict[(str, Mapping[(str, Dict[(Any, int)])])]),
                id="nested-mapping-of-primitives-to-nested-mapping-of-any-keys",
            ),
            pytest.param(
                (tuple[Literal["a", "b", "c"], Union[(Path, dict[(int, Class1)])]]),
                (Tuple[Optional[Literal["a", "b", "c"]], Union[(Path, Dict[(int, Class1)])]]),
                id="deeply-nested-complex-type",
            ),
        ]
    )

    return cases


# Precompute test cases for reuse
symmetric_cases = generate_symmetric_cases()
asymmetric_cases = generate_strict_asymmetric_cases()


@pytest.mark.parametrize(
    "type_,repr_",
    [
        pytest.param(str, "str", id="primitive-types"),
        pytest.param(Any, "Any", id="any"),
        pytest.param(Class1, "Class1", id="class"),
        pytest.param((List[str]), "List[str]", id="shallow-sequence-of-primitives"),
        pytest.param((list[str]), "list[str]", id="shallow-sequence-of-primitives"),
        pytest.param((List[Set[Sequence[str]]]), "List[Set[Sequence[str]]]", id="nested-sequence-of-primitives"),
        pytest.param((list[set[Sequence[str]]]), "list[set[Sequence[str]]]", id="nested-sequence-of-primitives"),
        pytest.param((List[Class1]), "List[Class1]", id="shallow-sequence-of-classes"),
        pytest.param((list[Class1]), "list[Class1]", id="shallow-sequence-of-classes"),
        pytest.param((List[Set[Sequence[Class1]]]), "List[Set[Sequence[Class1]]]", id="nested-sequence-of-classes"),
        pytest.param((list[set[Sequence[Class1]]]), "list[set[Sequence[Class1]]]", id="nested-sequence-of-classes"),
        pytest.param((Dict[(str, int)]), "Dict[str, int]", id="shallow-mapping-of-primitives"),
        pytest.param((dict[(str, int)]), "dict[str, int]", id="shallow-mapping-of-primitives"),
        pytest.param(
            (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
            "Dict[str, Mapping[str, Dict[str, int]]]",
            id="nested-mapping-of-primitives",
        ),
        pytest.param(
            (dict[(str, Mapping[(str, dict[(str, int)])])]),
            "dict[str, Mapping[str, dict[str, int]]]",
            id="nested-mapping-of-primitives",
        ),
        pytest.param(
            (Dict[(str, Mapping[(Any, Dict[(str, int)])])]),
            "Dict[str, Mapping[Any, Dict[str, int]]]",
            id="nested-mapping-of-primitives-with-any",
        ),
        pytest.param(
            (dict[(str, Mapping[(Any, dict[(str, int)])])]),
            "dict[str, Mapping[Any, dict[str, int]]]",
            id="nested-mapping-of-primitives-with-any",
        ),
        pytest.param((Dict[(str, Class1)]), "Dict[str, Class1]", id="shallow-mapping-of-classes"),
        pytest.param((dict[(str, Class1)]), "dict[str, Class1]", id="shallow-mapping-of-classes"),
        pytest.param(
            (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
            "Dict[str, Mapping[str, Dict[str, Class1]]]",
            id="nested-mapping-of-classes",
        ),
        pytest.param(
            (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
            "dict[str, Mapping[str, dict[str, Class1]]]",
            id="nested-mapping-of-classes",
        ),
        pytest.param((Literal["a", "b", "c"]), "Literal['a', 'b', 'c']", id="string-literal"),
        pytest.param((Literal[1, 2, 3]), "Literal[1, 2, 3]", id="primitive-literal"),
        pytest.param((Literal[Enum1.TEST1]), "Literal[Enum1.TEST1]", id="enum-literal"),
        pytest.param((int | str), "int | str", id="pep604-union"),
        pytest.param((int | None), "int | None", id="pep604-optional"),
        pytest.param((list[int] | None), "list[int] | None", id="pep604-optional-list"),
        pytest.param((dict[str, int] | None), "dict[str, int] | None", id="pep604-optional-dict"),
        pytest.param((tuple[int, ...]), "tuple[int, ...]", id="variable-length-tuple"),
        pytest.param((tuple[str | None, ...]), "tuple[str | None, ...]", id="variable-length-tuple-of-optional"),
        pytest.param((int | str | float), "int | str | float", id="pep604-multi-union"),
        pytest.param((int | str | None), "int | str | None", id="pep604-multi-union-with-none"),
        pytest.param((list[int | str]), "list[int | str]", id="pep604-list-of-union"),
        pytest.param((dict[str, int | None]), "dict[str, int | None]", id="pep604-dict-with-optional-value"),
    ],
)
def test_type_name(type_, repr_):
    assert _type_name(type_) == repr_


@pytest.mark.parametrize("callable_type", [Callable, ABCCallable])
@pytest.mark.parametrize(
    "parameters,return_type,expected",
    [
        ([int, str], bool, "Callable[[int, str], bool]"),
        ([], str, "Callable[[], str]"),
        (Ellipsis, str, "Callable[..., str]"),
        ([str], None, "Callable[[str], None]"),
        ([list[int]], dict[str, int], "Callable[[list[int]], dict[str, int]]"),
        ([Callable[[int], str]], bool, "Callable[[Callable[[int], str]], bool]"),
    ],
)
def test_type_name_preserves_callable_signature(callable_type, parameters, return_type, expected):
    assert _type_name(callable_type[parameters, return_type]) == expected


@pytest.mark.parametrize("callable_type", [Callable, ABCCallable])
def test_type_name_preserves_callable_parameter_specification(callable_type):
    parameters = ParamSpec("parameters")
    assert _type_name(callable_type[parameters, str]) == "Callable[parameters, str]"
    assert _type_name(callable_type[Concatenate[int, parameters], str]) == "Callable[Concatenate[int, parameters], str]"


if sys.version_info < (3, 14):

    @pytest.mark.parametrize(
        "type_,repr_",
        [
            pytest.param((Union[(bool, Class1)]), "Union[bool, Class1]", id="shallow-union"),
            pytest.param((Optional[int]), "Optional[int]", id="shallow-optional-with-primitive"),
            pytest.param((Optional[Any]), "Optional[Any]", id="shallow-optional-with-any"),
            pytest.param((Optional[Class1]), "Optional[Class1]", id="shallow-optional-with-class"),
            pytest.param((Union[(int, str, None)]), "Union[int, str, None]", id="union-with-none"),
            pytest.param((Optional[Union[(int, str)]]), "Union[int, str, None]", id="optional-of-union"),
            pytest.param(
                (Union[(List[int], str, None)]), "Union[List[int], str, None]", id="union-of-generic-with-none"
            ),
            pytest.param(
                (Tuple[(Optional[Literal["a", "b", "c"]], Union[(Path, Dict[(int, Class1)])])]),
                "Tuple[Optional[Literal['a', 'b', 'c']], Union[Path, Dict[int, Class1]]]",
                id="deeply-nested-complex-type",
            ),
            pytest.param(
                (tuple[(Optional[Literal["a", "b", "c"]], Union[(Path, dict[(int, Class1)])])]),
                "tuple[Optional[Literal['a', 'b', 'c']], Union[Path, dict[int, Class1]]]",
                id="deeply-nested-complex-type",
            ),
            pytest.param(
                (Optional[List[Set[Sequence[str]]]]),
                "Optional[List[Set[Sequence[str]]]]",
                id="optional-nested-sequence-of-primitives",
            ),
            pytest.param(
                (Optional[list[set[Sequence[str]]]]),
                "Optional[list[set[Sequence[str]]]]",
                id="optional-nested-sequence-of-primitives",
            ),
            pytest.param(
                (List[Set[Sequence[Optional[str]]]]),
                "List[Set[Sequence[Optional[str]]]]",
                id="nested-optional-sequence-of-primitives",
            ),
            pytest.param(
                (list[set[Sequence[Optional[str]]]]),
                "list[set[Sequence[Optional[str]]]]",
                id="nested-optional-sequence-of-primitives",
            ),
        ],
    )
    def test_type_name_union_and_optional(type_, repr_):
        """Tests for old typing.Union and typing.Optional types that are converted to builtins in python 3.14+."""
        assert _type_name(type_) == repr_


@pytest.mark.parametrize("sender_type, receiver_type", symmetric_cases)
def test_same_types_are_compatible_strict(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]


@pytest.mark.parametrize("sender_type, receiver_type", asymmetric_cases)
def test_asymmetric_types_are_compatible_strict(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]


@pytest.mark.parametrize("sender_type, receiver_type", asymmetric_cases)
def test_asymmetric_types_are_not_compatible_strict(sender_type, receiver_type):
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(List[int], Iterable[int], id="typing-list-to-iterable"),
        pytest.param(list[int], Iterable[int], id="list-to-iterable"),
        pytest.param(
            list[str | Path | ByteStream],
            Iterable[str | Path | ByteStream],
            id="list-of-file-sources-to-iterable-of-file-sources",
        ),
        pytest.param(list[Class3], Iterable[Class1], id="list-of-subclass-to-iterable-of-superclass"),
        pytest.param(list[int], Iterable[Any], id="list-to-iterable-of-any"),
        pytest.param(list[int], Iterable, id="list-to-bare-iterable"),
    ],
)
def test_list_is_compatible_with_iterable_strict(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type) == (True, None)


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(list[str], Iterable[int], id="list-to-iterable-with-incompatible-item-types"),
        pytest.param(list[Any], Iterable[int], id="list-of-any-to-typed-iterable"),
        pytest.param(list, Iterable[int], id="bare-list-to-typed-iterable"),
        pytest.param(Iterable[int], list[int], id="iterable-to-list"),
    ],
)
def test_list_and_iterable_are_not_compatible_strict(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type) == (False, None)


incompatible_type_cases = [
    pytest.param(Tuple[int, str], Tuple[Any], id="tuple-of-primitive-to-tuple-of-any-different-lengths"),
    pytest.param(tuple[int, str], tuple[Any], id="tuple-of-primitive-to-tuple-of-any-different-lengths"),
    pytest.param(int, str, id="different-primitives"),
    pytest.param(Class1, Class2, id="different-classes"),
    pytest.param((List[int]), (List[str]), id="different-lists-of-primitives"),
    pytest.param((list[int]), (list[str]), id="different-lists-of-primitives"),
    pytest.param((List[Class1]), (List[Class2]), id="different-lists-of-classes"),
    pytest.param((list[Class1]), (list[Class2]), id="different-lists-of-classes"),
    pytest.param((Literal["a", "b", "c"]), (Literal["x", "y"]), id="different-literal-of-same-primitive"),
    pytest.param((Literal["a", "x"]), (Literal["a", "b", "c"]), id="partially-overlapping-literals"),
    pytest.param((Literal[Enum1.TEST1]), (Literal[Enum1.TEST2]), id="different-literal-of-same-enum"),
    pytest.param(Literal["a"], int, id="string-literal-to-different-primitive"),
    pytest.param(Literal[1, "a"], int, id="mixed-literal-to-type-of-some-values"),
    pytest.param(Literal["a", "x"], Literal["a"] | int, id="literal-partially-matching-union-of-literal-and-type"),
    pytest.param(
        (List[Set[Sequence[str]]]), (List[Set[Sequence[bool]]]), id="nested-sequences-of-different-primitives"
    ),
    pytest.param(
        (list[set[Sequence[str]]]), (list[set[Sequence[bool]]]), id="nested-sequences-of-different-primitives"
    ),
    pytest.param(
        (List[Set[Sequence[str]]]), (Set[List[Sequence[str]]]), id="different-nested-sequences-of-same-primitives"
    ),
    pytest.param(
        (list[set[Sequence[str]]]), (set[list[Sequence[str]]]), id="different-nested-sequences-of-same-primitives"
    ),
    pytest.param(
        (List[Set[Sequence[Class1]]]), (List[Set[Sequence[Class2]]]), id="nested-sequences-of-different-classes"
    ),
    pytest.param(
        (list[set[Sequence[Class1]]]), (list[set[Sequence[Class2]]]), id="nested-sequences-of-different-classes"
    ),
    pytest.param(
        (List[Set[Sequence[Class1]]]), (Set[List[Sequence[Class1]]]), id="different-nested-sequences-of-same-class"
    ),
    pytest.param(
        (list[set[Sequence[Class1]]]), (set[list[Sequence[Class1]]]), id="different-nested-sequences-of-same-class"
    ),
    pytest.param((Dict[(str, int)]), (Dict[(int, int)]), id="different-dict-of-primitive-keys"),
    pytest.param((dict[(str, int)]), (dict[(int, int)]), id="different-dict-of-primitive-keys"),
    pytest.param((Dict[(str, int)]), (Dict[(str, float)]), id="different-dict-of-primitive-values"),
    pytest.param((dict[(str, int)]), (dict[(str, float)]), id="different-dict-of-primitive-values"),
    pytest.param((Dict[(str, Class1)]), (Dict[(str, Class2)]), id="different-dict-of-class-values"),
    pytest.param((dict[(str, Class1)]), (dict[(str, Class2)]), id="different-dict-of-class-values"),
    pytest.param((Dict[(str, Any)]), (Dict[(int, int)]), id="dict-of-Any-values-to-dict-of-primitives"),
    pytest.param((dict[(str, Any)]), (dict[(int, int)]), id="dict-of-Any-values-to-dict-of-primitives"),
    pytest.param((Dict[(str, Any)]), (Dict[(int, Class1)]), id="dict-of-Any-values-to-dict-of-classes"),
    pytest.param((dict[(str, Any)]), (dict[(int, Class1)]), id="dict-of-Any-values-to-dict-of-classes"),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
        (Mapping[(str, Dict[(str, Dict[(str, int)])])]),
        id="different-nested-mappings-of-same-primitives",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, int)])])]),
        (Mapping[(str, dict[(str, dict[(str, int)])])]),
        id="different-nested-mappings-of-same-primitives",
    ),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
        (Dict[(str, Mapping[(str, Dict[(int, int)])])]),
        id="same-nested-mappings-of-different-primitive-keys",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, int)])])]),
        (dict[(str, Mapping[(str, dict[(int, int)])])]),
        id="same-nested-mappings-of-different-primitive-keys",
    ),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
        (Dict[(str, Mapping[(int, Dict[(str, int)])])]),
        id="same-nested-mappings-of-different-higher-level-primitive-keys",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, int)])])]),
        (dict[(str, Mapping[(int, dict[(str, int)])])]),
        id="same-nested-mappings-of-different-higher-level-primitive-keys",
    ),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, int)])])]),
        (Dict[(str, Mapping[(str, Dict[(str, dict)])])]),
        id="same-nested-mappings-of-different-primitive-values",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, int)])])]),
        (dict[(str, Mapping[(str, dict[(str, dict)])])]),
        id="same-nested-mappings-of-different-primitive-values",
    ),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
        (Dict[(str, Mapping[(str, Dict[(str, Class2)])])]),
        id="same-nested-mappings-of-different-class-values",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
        (dict[(str, Mapping[(str, dict[(str, Class2)])])]),
        id="same-nested-mappings-of-different-class-values",
    ),
    pytest.param(
        (Dict[(str, Mapping[(str, Dict[(str, Class1)])])]),
        (Dict[(str, Mapping[(str, Dict[(str, Class2)])])]),
        id="same-nested-mappings-of-class-to-subclass-values",
    ),
    pytest.param(
        (dict[(str, Mapping[(str, dict[(str, Class1)])])]),
        (dict[(str, Mapping[(str, dict[(str, Class2)])])]),
        id="same-nested-mappings-of-class-to-subclass-values",
    ),
]


@pytest.mark.parametrize("sender_type, receiver_type", incompatible_type_cases)
def test_types_are_always_not_compatible_strict(sender_type, receiver_type):
    assert not _types_are_compatible(sender_type, receiver_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param((Union[(int, float)]), (Union[(int, str)]), id="partially-overlapping-unions-with-primitives"),
        pytest.param((Union[(int, Class1)]), (Union[(int, Class2)]), id="partially-overlapping-unions-with-classes"),
        pytest.param((int | float), (int | str), id="partially-overlapping-unions-with-primitives-pep604"),
        pytest.param((int | Class1), (int | Class2), id="partially-overlapping-unions-with-classes-pep604"),
    ],
)
def test_partially_overlapping_unions_are_not_compatible_strict(sender_type, receiver_type):
    assert not _types_are_compatible(sender_type, receiver_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(List[int], List, id="list-of-primitive-to-bare-list"),
        pytest.param(Dict[str, int], Dict, id="dict-of-primitive-to-bare-dict"),
        pytest.param(Set[float], Set, id="set-of-primitive-to-bare-set"),
        pytest.param(Tuple[int, str], Tuple, id="tuple-of-primitive-to-bare-tuple"),
        pytest.param(list[int], list, id="list-of-primitive-to-bare-list-pep585"),
        pytest.param(dict[str, int], dict, id="dict-of-primitive-to-bare-dict-pep585"),
        pytest.param(set[float], set, id="set-of-primitive-to-bare-set-pep585"),
        pytest.param(tuple[int, str], tuple, id="tuple-of-primitive-to-bare-tuple-pep585"),
    ],
)
def test_container_of_primitive_to_bare_container_strict(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]
    # Bare container types should not be compatible with their typed counterparts
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(List[Any], List, id="list-of-any-to-bare-list"),
        pytest.param(Dict[Any, Any], Dict, id="dict-of-any-to-bare-dict"),
        pytest.param(Set[Any], Set, id="set-of-any-to-bare-set"),
        pytest.param(Tuple[Any], Tuple, id="tuple-of-any-to-bare-tuple"),
        pytest.param(Callable[[Any], Any], Callable, id="callable-of-any-to-bare-callable"),
        pytest.param(list[Any], list, id="list-of-any-to-bare-list"),
        pytest.param(dict[Any, Any], dict, id="dict-of-any-to-bare-dict"),
        pytest.param(set[Any], set, id="set-of-any-to-bare-set"),
        pytest.param(tuple[Any], tuple, id="tuple-of-any-to-bare-tuple"),
    ],
)
def test_container_of_any_to_bare_container_strict(sender_type, receiver_type):
    # Both are compatible
    assert _types_are_compatible(sender_type, receiver_type)[0]
    assert _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(Literal["test"], Literal, id="literal-to-bare-literal"),
        pytest.param(Union[str, int], Union, id="union-to-bare-union"),
        pytest.param(Optional[str], Optional, id="optional-to-bare-optional"),
        pytest.param(str | int, Union, id="pep604-union-to-bare-union"),
        pytest.param(str | None, Optional, id="pep604-optional-to-bare-optional"),
    ],
)
def test_always_incompatible_bare_types(sender_type, receiver_type):
    # Neither are compatible
    assert not _types_are_compatible(sender_type, receiver_type)[0]
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        # Nested Lists
        pytest.param(List[List[int]], List[List], id="nested-list-to-partially-bare-list"),
        pytest.param(List[List[int]], List, id="nested-list-to-bare-list"),
        pytest.param(list[list[int]], list[list], id="nested-list-to-partially-bare-list"),
        pytest.param(list[list[int]], list, id="nested-list-to-bare-list"),
        # Nested Dicts
        pytest.param(Dict[str, Dict[str, int]], Dict[str, Dict], id="nested-dict-to-partially-bare-dict"),
        pytest.param(Dict[str, Dict[str, int]], Dict, id="nested-dict-to-bare-dict"),
        pytest.param(dict[str, dict[str, int]], dict[str, dict], id="nested-dict-to-partially-bare-dict"),
        pytest.param(dict[str, dict[str, int]], dict, id="nested-dict-to-bare-dict"),
        # Nested Sets
        pytest.param(Set[Set[int]], Set[Set], id="nested-set-to-partially-bare-set"),
        pytest.param(Set[Set[int]], Set, id="nested-set-to-bare-set"),
        pytest.param(set[set[int]], set[set], id="nested-set-to-partially-bare-set"),
        pytest.param(set[set[int]], set, id="nested-set-to-bare-set"),
        # Nested Tuples
        pytest.param(Tuple[Tuple[int, str], bool], Tuple[Tuple, bool], id="nested-tuple-to-partially-bare-tuple"),
        pytest.param(Tuple[Tuple[int, str], bool], Tuple, id="nested-tuple-to-bare-tuple"),
        pytest.param(tuple[tuple[int, str], bool], tuple[tuple, bool], id="nested-tuple-to-partially-bare-tuple"),
        pytest.param(tuple[tuple[int, str], bool], tuple, id="nested-tuple-to-bare-tuple"),
        # Mixed nesting
        pytest.param(List[Dict[str, int]], List[Dict], id="list-of-dict-to-list-of-bare-dict"),
        pytest.param(Dict[str, List[int]], Dict[str, List], id="dict-with-list-to-dict-with-bare-list"),
        pytest.param(Set[Tuple[int, str]], Set[Tuple], id="set-of-tuple-to-set-of-bare-tuple"),
        pytest.param(
            Tuple[List[int], Dict[str, bool]], Tuple[List, Dict], id="tuple-of-containers-to-tuple-of-bare-containers"
        ),
        pytest.param(list[dict[str, int]], list[dict], id="list-of-dict-to-list-of-bare-dict"),
        pytest.param(dict[str, list[int]], dict[str, list], id="dict-with-list-to-dict-with-bare-list"),
        pytest.param(set[tuple[int, str]], set[tuple], id="set-of-tuple-to-set-of-bare-tuple"),
        pytest.param(
            tuple[list[int], dict[str, bool]], tuple[list, dict], id="tuple-of-containers-to-tuple-of-bare-containers"
        ),
        # Triple nesting
        pytest.param(List[List[List[int]]], List[List[List]], id="triple-nested-list-to-partially-bare"),
        pytest.param(List[List[List[int]]], List[List], id="triple-nested-list-to-double-bare"),
        pytest.param(List[List[List[int]]], List, id="triple-nested-list-to-completely-bare"),
        pytest.param(list[list[list[int]]], list[list[list]], id="triple-nested-list-to-partially-bare"),
        pytest.param(list[list[list[int]]], list[list], id="triple-nested-list-to-double-bare"),
        pytest.param(list[list[list[int]]], list, id="triple-nested-list-to-completely-bare"),
    ],
)
def test_nested_container_compatibility(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]
    # Bare container types should not be compatible with their typed counterparts
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(Callable[[int, str], bool], Callable, id="callable-to-bare-callable"),
        pytest.param(Callable[[List], int], Callable[[List], Any], id="callable-list-int-to-any"),
        pytest.param(Callable[[list], int], Callable[[list], Any], id="callable-list-int-to-any"),
    ],
)
def test_callable_compatibility(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(
            Callable[[Callable[[int], str]], List[str]], Callable, id="callable-with-nested-types-to-bare-callable"
        ),
        pytest.param(
            Callable[[Callable[[int], str]], List[str]],
            Callable[[Callable[[Any], Any]], Any],
            id="double-nested-callable",
        ),
        pytest.param(
            Callable[[Callable[[Callable[[int], str]], bool]], str],
            Callable[[Callable[[Callable[[Any], Any]], Any]], Any],
            id="triple-nested-callable",
        ),
    ],
)
def test_nested_callable_compatibility(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]
    # Bare callable container types should not be compatible with their typed counterparts
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(
            Callable[[int, str], bool], Callable[[int, str], List], id="callable-to-callable-with-different-return-type"
        ),
        pytest.param(
            Callable[[int, int], bool], Callable[[int, str], bool], id="callable-to-callable-with-different-args-type"
        ),
        pytest.param(
            Callable[[int, str], bool], Callable[[int, str, int], bool], id="callable-to-callable-with-different-args"
        ),
        pytest.param(Callable[[int, str], bool], Callable[[int], bool], id="callable-to-callable-with-fewer-args"),
    ],
)
def test_always_incompatible_callable_types(sender_type, receiver_type):
    assert not _types_are_compatible(sender_type, receiver_type)[0]
    assert not _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(Callable[..., int], Callable[[int], int], id="ellipsis-callable-to-typed-callable"),
        pytest.param(Callable[[int, str], bool], Callable[..., bool], id="typed-callable-to-ellipsis-callable"),
        pytest.param(
            Callable[[Callable[..., int]], str],
            Callable[[Callable[[int], int]], str],
            id="nested-ellipsis-callable-to-nested-typed-callable",
        ),
        pytest.param(Callable, Callable[..., Any], id="bare-callable-to-ellipsis-callable"),
    ],
)
def test_callable_with_ellipsis_parameters_is_compatible(sender_type, receiver_type):
    # An Ellipsis parameter list matches parameters of any signature, in both directions
    assert _types_are_compatible(sender_type, receiver_type)[0]
    assert _types_are_compatible(receiver_type, sender_type)[0]


@pytest.mark.parametrize(
    "sender_type,receiver_type",
    [
        pytest.param(Callable[..., str], Callable[[int], int], id="ellipsis-callable-to-callable-wrong-return-type"),
        pytest.param(Callable[[int], int], Callable[..., str], id="typed-callable-to-ellipsis-wrong-return-type"),
    ],
)
def test_callable_with_ellipsis_parameters_incompatible_return_type(sender_type, receiver_type):
    assert not _types_are_compatible(sender_type, receiver_type)[0]
    assert not _types_are_compatible(receiver_type, sender_type)[0]


nested_container_types = [tuple[Literal["a", "b", "c"] | None, Path | dict[int, Class1]]]
extras = [int | str]


def generate_symmetric_cases_pep_604():
    return [pytest.param(t, t, id=generate_id(t, t)) for t in nested_container_types + extras]


def generate_strict_asymmetric_cases_pep_604():
    cases = []

    # Primitives: UnionType
    for t in (
        primitive_types + class_types + container_types + literals + haystack_types + nested_container_types + extras
    ):
        cases.append(pytest.param(t, t | None, id=generate_id(t, t | None)))  # type: ignore[operator]
        cases.append(pytest.param(t, t | complex, id=generate_id(t, t | complex)))

    # Classes: UnionType
    for cls in class_types:
        cases.append(pytest.param(cls, cls | None, id=generate_id(cls, cls | None)))
        cases.append(pytest.param(cls, cls | complex, id=generate_id(cls, cls | complex)))

    # Subclass → Superclass
    cases.extend(
        [
            # Subclass → Union of Superclass and other type
            pytest.param(Class3, int | Class1, id=generate_id(Class3, int | Class1))
        ]
    )

    # Containers: Optional, Union, and Any compatibility
    for container in container_types:
        cases.append(
            pytest.param(
                container,
                container | None,  # type: ignore[operator]
                id=generate_id(container, container | None),  # type: ignore[operator]
            )
        )
        cases.append(pytest.param(container, container | int, id=generate_id(container, container | int)))

    # builtins Extra container cases
    cases.extend(
        [
            pytest.param(
                (tuple[Literal["a", "b", "c"], Path | dict[int, Class1]]),
                (tuple[Literal["a", "b", "c"] | None, Path | dict[int, Class1]]),
                id="deeply-nested-complex-type",
            )
        ]
    )

    # mixing typing and builtins extra container cases
    cases.extend(
        [
            pytest.param(
                (tuple[Literal["a", "b", "c"], Path | dict[int, Class1]]),
                (Tuple[Optional[Literal["a", "b", "c"]], Union[Path, Dict[int, Class1]]]),
                id="deeply-nested-complex-type",
            )
        ]
    )

    return cases


# Precompute test cases for reuse
symmetric_cases_pep_604 = generate_symmetric_cases_pep_604()
asymmetric_cases_pep_604 = generate_strict_asymmetric_cases_pep_604()


@pytest.mark.parametrize(
    "type_,repr_",
    [
        pytest.param((bool | Class1), "bool | Class1", id="shallow-union"),
        pytest.param(list[str] | None, "list[str] | None", id="shallow-optional-with-sequence-of-primitives"),
        pytest.param(
            (list[set[Sequence[str]]] | None),
            "list[set[Sequence[str]]] | None",
            id="optional-nested-sequence-of-primitives",
        ),
    ],
)
def test_type_name_pep_604(type_, repr_):
    assert _type_name(type_) == repr_


def test_type_name_pep_604_explicit():
    """Sometimes the internal str | None can be treated as an Optional instead of a UnionType"""
    type_name = _type_name(list[set[Sequence[str | None]]])
    assert type_name == "list[set[Sequence[str | None]]]" or type_name == "list[set[Sequence[Optional[str]]]]"
    type_name = _type_name(tuple[Literal["a", "b", "c"] | None, Path | dict[int, Class1]])
    assert (
        type_name == "tuple[Literal['a', 'b', 'c'] | None, Path | dict[int, Class1]]"
        or type_name == "tuple[Optional[Literal['a', 'b', 'c']], Path | dict[int, Class1]]"
    )


@pytest.mark.parametrize("sender_type, receiver_type", symmetric_cases_pep_604)
def test_same_types_are_compatible_strict_pep_604(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]


@pytest.mark.parametrize("sender_type, receiver_type", asymmetric_cases_pep_604)
def test_asymmetric_types_are_compatible_strict_pep_604(sender_type, receiver_type):
    assert _types_are_compatible(sender_type, receiver_type)[0]


def test_contains_type():
    assert _contains_type(container=str, target=str) is True

    assert _contains_type(container=Union[bool, str], target=str) is True
    assert _contains_type(container=bool | str, target=str) is True

    assert _contains_type(container=Union[bool, str], target=bool) is True
    assert _contains_type(container=bool | str, target=bool) is True

    assert _contains_type(container=Union[bool, str], target=Union[bool, str]) is True
    assert _contains_type(container=bool | str, target=bool | str) is True

    assert _contains_type(container=Union[bool, str], target=int) is False
    assert _contains_type(container=bool | str, target=int) is False

    assert _contains_type(container=Optional[str], target=str) is True
    assert _contains_type(container=str | None, target=str) is True


class TestConversion:
    def test_strategy_priority_covers_all_strategies(self):
        assert set(_STRATEGY_PRIORITY) == set(ConversionStrategy)

    def test_chat_message_to_str(self):
        with pytest.raises(ValueError, match="Cannot convert `ChatMessage` to `str` because it has no text. "):
            _chat_message_to_str(value=ChatMessage.from_assistant())

        assert _chat_message_to_str(value=ChatMessage.from_assistant("Hello")) == "Hello"

    def test_get_first_item(self):
        with pytest.raises(ValueError, match="Cannot get first item of an empty list. "):
            _get_first_item(value=[])

        assert _get_first_item(value=["Hello"]) == "Hello"
        assert _get_first_item(value=[ChatMessage.from_assistant("Hello")]) == ChatMessage.from_assistant("Hello")

    def test_get_first_item_rejects_multi_element_list(self):
        with pytest.raises(ValueError, match="Cannot unwrap a list of 2 items to a single value"):
            _get_first_item(value=["a", "b"])
        with pytest.raises(ValueError, match="Cannot unwrap a list of 3 items to a single value"):
            _get_first_item(value=[1, 2, 3])

    def test_types_are_compatible_with_conversion(self):
        assert _types_are_compatible(sender=Optional[str], receiver=str) == (False, None)
        assert _types_are_compatible(sender=str | None, receiver=str) == (False, None)

        assert _types_are_compatible(sender=int, receiver=str) == (False, None)

        assert _types_are_compatible(sender=str, receiver=Optional[str]) == (True, None)
        assert _types_are_compatible(sender=str, receiver=str | None) == (True, None)

        assert _types_are_compatible(sender=str, receiver=Union[str, int]) == (True, None)
        assert _types_are_compatible(sender=str, receiver=str | int) == (True, None)

        assert _types_are_compatible(sender=ChatMessage, receiver=str) == (True, ConversionStrategy.CHAT_MESSAGE_TO_STR)
        assert _types_are_compatible(sender=str, receiver=ChatMessage) == (True, ConversionStrategy.STR_TO_CHAT_MESSAGE)

        assert _types_are_compatible(sender=str, receiver=List[str]) == (True, ConversionStrategy.WRAP)
        assert _types_are_compatible(sender=str, receiver=list[str]) == (True, ConversionStrategy.WRAP)
        assert _types_are_compatible(sender=Literal["a"], receiver=list[str]) == (True, ConversionStrategy.WRAP)
        assert _types_are_compatible(sender=Literal["a", "b"], receiver=List[str]) == (True, ConversionStrategy.WRAP)
        assert _types_are_compatible(sender=Literal["a"], receiver=list[int]) == (False, None)

        assert _types_are_compatible(sender=ChatMessage, receiver=List[str]) == (
            True,
            ConversionStrategy.WRAP_CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=list[str]) == (
            True,
            ConversionStrategy.WRAP_CHAT_MESSAGE_TO_STR,
        )

        assert _types_are_compatible(sender=str, receiver=List[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP_STR_TO_CHAT_MESSAGE,
        )
        assert _types_are_compatible(sender=str, receiver=list[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP_STR_TO_CHAT_MESSAGE,
        )

        assert _types_are_compatible(sender=List[str], receiver=str) == (True, ConversionStrategy.UNWRAP)
        assert _types_are_compatible(sender=list[str], receiver=str) == (True, ConversionStrategy.UNWRAP)

        assert _types_are_compatible(sender=List[ChatMessage], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP,
        )
        assert _types_are_compatible(sender=list[ChatMessage], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP,
        )

        assert _types_are_compatible(sender=List[ChatMessage], receiver=str) == (
            True,
            ConversionStrategy.UNWRAP_CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=list[ChatMessage], receiver=str) == (
            True,
            ConversionStrategy.UNWRAP_CHAT_MESSAGE_TO_STR,
        )

        assert _types_are_compatible(sender=List[str], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP_STR_TO_CHAT_MESSAGE,
        )
        assert _types_are_compatible(sender=list[str], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP_STR_TO_CHAT_MESSAGE,
        )

        assert _types_are_compatible(sender=str | ChatMessage, receiver=str) == (False, None)
        assert _types_are_compatible(sender=str | int, receiver=int) == (False, None)

        # multi-level unwrap not supported
        assert _types_are_compatible(sender=List[List[str]], receiver=List[str]) == (False, None)
        assert _types_are_compatible(sender=list[list[str]], receiver=list[str]) == (False, None)

        # multi-level wrap not supported
        assert _types_are_compatible(sender=str, receiver=List[List[str]]) == (False, None)

        ### Union inner types in list sender
        assert _types_are_compatible(sender=list[str | int], receiver=ChatMessage) == (False, None)
        assert _types_are_compatible(sender=List[str | int], receiver=ChatMessage) == (False, None)
        assert _types_are_compatible(sender=list[Union[str, int]], receiver=str) == (False, None)
        assert _types_are_compatible(sender=List[Union[str, int]], receiver=str) == (False, None)

        assert _types_are_compatible(sender=list[str | int], receiver=str) == (False, None)
        assert _types_are_compatible(sender=list[str | ChatMessage], receiver=ChatMessage) == (False, None)
        assert _types_are_compatible(sender=list[str | ChatMessage], receiver=str) == (False, None)
        assert _types_are_compatible(sender=list[str | None], receiver=str) == (False, None)
        assert _types_are_compatible(sender=List[Optional[str]], receiver=str) == (False, None)

    def test_union_in_receiver_conversion(self):
        assert _types_are_compatible(sender=ChatMessage, receiver=str | int) == (
            True,
            ConversionStrategy.CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=str, receiver=ChatMessage | int) == (
            True,
            ConversionStrategy.STR_TO_CHAT_MESSAGE,
        )

        assert _types_are_compatible(sender=int, receiver=str | ChatMessage) == (False, None)

        assert _types_are_compatible(sender=ChatMessage, receiver=list[ChatMessage] | None) == (
            True,
            ConversionStrategy.WRAP,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=Optional[list[ChatMessage]]) == (
            True,
            ConversionStrategy.WRAP,
        )

    def test_union_in_receiver_strategy_priority(self):
        assert _types_are_compatible(sender=ChatMessage, receiver=list[str] | list[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=Union[list[str], list[ChatMessage]]) == (
            True,
            ConversionStrategy.WRAP,
        )

        assert _types_are_compatible(sender=str, receiver=list[str] | list[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP,
        )

        assert _types_are_compatible(sender=list[ChatMessage], receiver=str | ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP,
        )
        assert _types_are_compatible(sender=list[str], receiver=str | ChatMessage) == (True, ConversionStrategy.UNWRAP)

        assert _types_are_compatible(sender=ChatMessage, receiver=Union[str, list[str]]) == (
            True,
            ConversionStrategy.CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=str | list[str]) == (
            True,
            ConversionStrategy.CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=list[str] | str) == (
            True,
            ConversionStrategy.CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=str, receiver=Union[ChatMessage, list[ChatMessage]]) == (
            True,
            ConversionStrategy.STR_TO_CHAT_MESSAGE,
        )

        assert _types_are_compatible(sender=ChatMessage, receiver=str | list[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP,
        )
        assert _types_are_compatible(sender=str, receiver=Union[list[str], ChatMessage]) == (
            True,
            ConversionStrategy.WRAP,
        )
        assert _types_are_compatible(sender=ChatMessage, receiver=str | list[str] | list[ChatMessage]) == (
            True,
            ConversionStrategy.WRAP,
        )

    def test_convert_value(self):
        with pytest.raises(ValueError, match="Cannot convert `ChatMessage` to `str` because it has no text. "):
            _convert_value(
                value=ChatMessage.from_assistant(), conversion_strategy=ConversionStrategy.CHAT_MESSAGE_TO_STR
            )

        assert (
            _convert_value(
                value=ChatMessage.from_assistant("Hello"), conversion_strategy=ConversionStrategy.CHAT_MESSAGE_TO_STR
            )
            == "Hello"
        )
        assert _convert_value(
            value="Hello", conversion_strategy=ConversionStrategy.STR_TO_CHAT_MESSAGE
        ) == ChatMessage.from_user("Hello")

        assert _convert_value(value="Hello", conversion_strategy=ConversionStrategy.WRAP) == ["Hello"]
        assert _convert_value(
            value=ChatMessage.from_assistant("Hello"), conversion_strategy=ConversionStrategy.WRAP
        ) == [ChatMessage.from_assistant("Hello")]
        assert _convert_value(
            value=ChatMessage.from_assistant("Hello"), conversion_strategy=ConversionStrategy.WRAP_CHAT_MESSAGE_TO_STR
        ) == ["Hello"]
        assert _convert_value(value="Hello", conversion_strategy=ConversionStrategy.WRAP_STR_TO_CHAT_MESSAGE) == [
            ChatMessage.from_user("Hello")
        ]

        assert _convert_value(value=["Hello"], conversion_strategy=ConversionStrategy.UNWRAP) == "Hello"
        assert _convert_value(
            value=[ChatMessage.from_assistant("Hello")], conversion_strategy=ConversionStrategy.UNWRAP
        ) == ChatMessage.from_assistant("Hello")

        assert _convert_value(
            value=["Hello"], conversion_strategy=ConversionStrategy.UNWRAP_STR_TO_CHAT_MESSAGE
        ) == ChatMessage.from_user("Hello")
        assert (
            _convert_value(
                value=[ChatMessage.from_assistant("Hello")],
                conversion_strategy=ConversionStrategy.UNWRAP_CHAT_MESSAGE_TO_STR,
            )
            == "Hello"
        )

    def test_unwrap_rejects_non_str_chatmessage_inner_types(self):
        assert _types_are_compatible(sender=List[Document], receiver=Document) == (False, None)
        assert _types_are_compatible(sender=list[Document], receiver=Document) == (False, None)
        assert _types_are_compatible(sender=List[GeneratedAnswer], receiver=GeneratedAnswer) == (False, None)
        assert _types_are_compatible(sender=list[GeneratedAnswer], receiver=GeneratedAnswer) == (False, None)
        assert _types_are_compatible(sender=List[ByteStream], receiver=ByteStream) == (False, None)
        assert _types_are_compatible(sender=list[ByteStream], receiver=ByteStream) == (False, None)

        assert _types_are_compatible(sender=List[int], receiver=int) == (False, None)
        assert _types_are_compatible(sender=list[int], receiver=int) == (False, None)
        assert _types_are_compatible(sender=List[float], receiver=float) == (False, None)
        assert _types_are_compatible(sender=List[bytes], receiver=bytes) == (False, None)
        assert _types_are_compatible(sender=List[dict], receiver=dict) == (False, None)

        assert _types_are_compatible(sender=List[Class1], receiver=Class1) == (False, None)
        assert _types_are_compatible(sender=list[Class1], receiver=Class1) == (False, None)
        assert _types_are_compatible(sender=List[Class3], receiver=Class1) == (False, None)

        assert _types_are_compatible(sender=list[Document], receiver=Optional[Document]) == (False, None)
        assert _types_are_compatible(sender=list[Document], receiver=Document | None) == (False, None)
        assert _types_are_compatible(sender=list[Document], receiver=Union[Document, int]) == (False, None)

        # subclasses of str / ChatMessage are intentionally NOT allowed
        class MyStr(str):
            __slots__ = ()

        assert _types_are_compatible(sender=list[MyStr], receiver=str) == (False, None)

        # Other shapes that should never unwrap
        assert _types_are_compatible(sender=list[Any], receiver=str) == (False, None)
        assert _types_are_compatible(sender=list[list[str]], receiver=str) == (False, None)
        assert _types_are_compatible(sender=list[str | None], receiver=ChatMessage) == (False, None)
        assert _types_are_compatible(sender=list[ChatMessage | None], receiver=str) == (False, None)

        assert _types_are_compatible(sender=List[str], receiver=str) == (True, ConversionStrategy.UNWRAP)
        assert _types_are_compatible(sender=List[ChatMessage], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP,
        )
        assert _types_are_compatible(sender=List[str], receiver=ChatMessage) == (
            True,
            ConversionStrategy.UNWRAP_STR_TO_CHAT_MESSAGE,
        )
        assert _types_are_compatible(sender=List[ChatMessage], receiver=str) == (
            True,
            ConversionStrategy.UNWRAP_CHAT_MESSAGE_TO_STR,
        )
        assert _types_are_compatible(sender=list[str], receiver=Optional[str]) == (True, ConversionStrategy.UNWRAP)
        assert _types_are_compatible(sender=list[ChatMessage], receiver=Optional[ChatMessage]) == (
            True,
            ConversionStrategy.UNWRAP,
        )

    def test_convert_value_unwrap_raises_on_multi_element_list(self):
        with pytest.raises(ValueError, match="Cannot unwrap a list of 2 items to a single value"):
            _convert_value(value=["a", "b"], conversion_strategy=ConversionStrategy.UNWRAP)
        with pytest.raises(ValueError, match="Cannot unwrap a list of 2 items to a single value"):
            _convert_value(value=["a", "b"], conversion_strategy=ConversionStrategy.UNWRAP_STR_TO_CHAT_MESSAGE)
        with pytest.raises(ValueError, match="Cannot unwrap a list of 2 items to a single value"):
            _convert_value(
                value=[ChatMessage.from_assistant("x"), ChatMessage.from_assistant("y")],
                conversion_strategy=ConversionStrategy.UNWRAP_CHAT_MESSAGE_TO_STR,
            )
        assert _convert_value(value=["only"], conversion_strategy=ConversionStrategy.UNWRAP) == "only"

    def test_union_in_sender_problem(self):
        # Case 1: sender is a union that includes the type that can be converted
        # If sender is `str | ChatMessage` and receiver is `str`, it is NOT compatible
        # because the `str` part of the sender doesn't need conversion, while the `ChatMessage` part does.
        # Allowing this would lead to runtime errors if a `str` is actually sent.
        is_compatible, strategy = _types_are_compatible(sender=str | ChatMessage, receiver=str)
        assert not is_compatible
        assert strategy is None


def unresolvable_annotation(document: "Unimportable") -> None: ...  # type: ignore[name-defined]  # noqa: F821


class TestResolveParameterTypes:
    def test_resolves_postponed_annotations(self):
        assert _resolve_parameter_types(retrieve) == {"query": str, "documents": list[Document], "top_k": Optional[int]}

    def test_keeps_annotated_metadata_with_include_extras(self):
        def function(city: "Annotated[str, 'the city']") -> None: ...

        assert _resolve_parameter_types(function) == {"city": str}
        assert _resolve_parameter_types(function, include_extras=True) == {"city": Annotated[str, "the city"]}

    def test_keeps_eagerly_evaluated_annotations(self):
        # `top_k` keeps the annotation it was written with, it is not widened to `int | None` because of its default.
        def function(documents: list[Document], top_k: int = None) -> None: ...  # type: ignore[assignment]

        assert _resolve_parameter_types(function) == {"documents": list[Document], "top_k": int}

    def test_includes_parameters_without_annotation(self):
        def function(query, top_k: int) -> None: ...  # type: ignore[no-untyped-def]

        assert _resolve_parameter_types(function) == {"query": Parameter.empty, "top_k": int}

    def test_keeps_unresolvable_annotation_as_string(self):
        assert _resolve_parameter_types(unresolvable_annotation) == {"document": "Unimportable"}

    def test_keeps_annotations_of_target_that_cannot_carry_them(self):
        # A partial is not a module, class, method or function, so its annotations cannot be resolved at all.
        assert _resolve_parameter_types(partial(retrieve, "query")) == {
            "documents": "list[Document]",
            "top_k": "int | None",
        }
