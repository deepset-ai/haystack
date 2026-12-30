# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Annotated

from haystack import component
from haystack.core.component.types import Variadic


@component
class HelloUsingFutureAnnotations:
    @component.output_types(output=str)
    def run(self, word: str) -> dict[str, str]:
        """Takes a string in input and returns "Hello, <string>!"in output."""
        return {"output": f"Hello, {word}!"}


@component
class VariadicUsingFutureAnnotations:
    @component.output_types(total=int)
    def run(self, values: Variadic[int]) -> dict[str, int]:
        """Sums all received values."""
        return {"total": sum(values)}


@component
class AnnotatedUsingFutureAnnotations:
    @component.output_types(output=str)
    def run(self, word: Annotated[str, "the word to greet"]) -> dict[str, str]:
        """Takes a string in input and returns "Hello, <string>!" in output."""
        return {"output": f"Hello, {word}!"}
