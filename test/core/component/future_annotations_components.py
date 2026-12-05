# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# The components below must live in a module of their own so that `from __future__ import annotations` applies to them
# and their annotations are stored as strings (postponed evaluation).
from __future__ import annotations

from haystack.core.component import component
from haystack.core.component.types import GreedyVariadic, Variadic


@component
class VariadicUsingFutureAnnotations:
    @component.output_types(total=int)
    def run(self, items: Variadic[int]) -> dict[str, int]:
        return {"total": sum(items)}


@component
class GreedyVariadicUsingFutureAnnotations:
    @component.output_types(items=list[int])
    def run(self, items: GreedyVariadic[int]) -> dict[str, list[int]]:
        return {"items": list(items)}


@component
class AsyncVariadicUsingFutureAnnotations:
    @component.output_types(total=int)
    def run(self, items: Variadic[int]) -> dict[str, int]:
        return {"total": sum(items)}

    @component.output_types(total=int)
    async def run_async(self, items: Variadic[int]) -> dict[str, int]:
        return {"total": sum(items)}
