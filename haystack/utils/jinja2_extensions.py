# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from typing import Any

from jinja2 import Environment, meta, nodes
from jinja2.ext import Extension

from haystack.lazy_imports import LazyImport

with LazyImport(message='Run "pip install arrow>=1.3.0"') as arrow_import:
    import arrow


class Jinja2TimeExtension(Extension):
    """A Jinja2 extension for formatting dates and times."""

    # Syntax for current date
    tags = {"now"}

    def __init__(self, environment: Environment) -> None:
        """
        Initializes the JinjaTimeExtension object.

        :param environment: The Jinja2 environment to initialize the extension with.
            It provides the context where the extension will operate.
        """
        arrow_import.check()
        super().__init__(environment)

    @staticmethod
    def _get_datetime(
        timezone: str, operator: str | None = None, offset: str | None = None, datetime_format: str | None = None
    ) -> str:
        """
        Get the current datetime based on timezone, apply any offset if provided, and format the result.

        :param timezone: The timezone string (e.g., 'UTC' or 'America/New_York') for which the current
            time should be fetched.
        :param operator: The operator ('+' or '-') to apply to the offset (used for adding/subtracting intervals).
            Defaults to None if no offset is applied, otherwise default is '+'.
        :param offset: The offset string in the format 'interval=value' (e.g., 'hours=2,days=1') specifying how much
            to adjust the datetime. The intervals can be any valid interval accepted
            by Arrow (e.g., hours, days, weeks, months). The value may carry its own sign
            (e.g., 'hours=-2'), which is applied on top of the operator. Defaults to None if no adjustment
            is needed.
        :param datetime_format: The format string to use for formatting the output datetime.
            Defaults to '%Y-%m-%d %H:%M:%S' if not provided.
        :raises ValueError: If the timezone is invalid, or if the offset or operator cannot be applied.
        """
        try:
            dt = arrow.now(timezone)
        except Exception as e:
            raise ValueError(f"Invalid timezone {timezone}: {e}") from e

        if offset and operator:
            if operator not in ("+", "-"):
                raise ValueError(f"Invalid offset or operator {offset}, {operator}: operator must be '+' or '-'")
            try:
                # Parse each value as a signed float, e.g. 'hours=-2' -> {"hours": -2.0}
                parsed_offset: dict[str, float] = {
                    interval.strip(): float(value.strip())
                    for param in offset.split(",")
                    for interval, value in [param.split("=")]
                }
                # Apply the operator's sign, then shift the datetime fields based on the parsed offset
                replace_params: dict[str, Any] = {
                    interval: value if operator == "+" else -value for interval, value in parsed_offset.items()
                }
                dt = dt.shift(**replace_params)
            except (ValueError, AttributeError) as e:
                raise ValueError(f"Invalid offset or operator {offset}, {operator}: {e}") from e

        # Use the provided format or fallback to the default one
        datetime_format = datetime_format or "%Y-%m-%d %H:%M:%S"

        return dt.strftime(datetime_format)

    def parse(self, parser: Any) -> nodes.Node | list[nodes.Node]:
        """
        Parse the template expression to determine how to handle the datetime formatting.

        :param parser: The parser object that processes the template expressions and manages the syntax tree.
            It's used to interpret the template's structure.
        """
        lineno = next(parser.stream).lineno
        node = parser.parse_expression()
        # Check if a custom datetime format is provided after a comma
        datetime_format = parser.parse_expression() if parser.stream.skip_if("comma") else nodes.Const(None)

        # Default Add when no operator is provided
        operator = "+" if isinstance(node, nodes.Add) else "-"
        # Call the _get_datetime method with the appropriate operator and offset, if exist
        call_method = self.call_method(
            "_get_datetime",
            [node.left, nodes.Const(operator), node.right, datetime_format]
            if isinstance(node, (nodes.Add, nodes.Sub))
            else [node, nodes.Const(None), nodes.Const(None), datetime_format],
            lineno=lineno,
        )

        return nodes.Output([call_method], lineno=lineno)


def _collect_assigned_variables(ast: nodes.Template) -> set[str]:
    """
    Extract variables assigned within the Jinja2 template AST.

    :param ast: The Jinja2 Abstract Syntax Tree (AST) of the template.

    :returns:
        A set of variable names that are assigned within the template.
    """
    # Collect all variables assigned inside the template via {% set x = ... %} or {% set x %}...{% endset %}
    assigned_variables = set()
    assignments: list[nodes.Assign | nodes.AssignBlock] = [
        *ast.find_all(nodes.Assign),
        *ast.find_all(nodes.AssignBlock),
    ]

    for node in assignments:
        if isinstance(node.target, nodes.Name):
            assigned_variables.add(node.target.name)
        elif isinstance(node.target, (nodes.List, nodes.Tuple)):
            for name_node in node.target.items:
                if isinstance(name_node, nodes.Name):
                    assigned_variables.add(name_node.name)

    return assigned_variables


def _extract_template_variables_and_assignments(env: Environment, template: str) -> tuple[set[str], set[str]]:
    """
    Extract variables from a Jinja2 template and variables assigned within it.

    :param env: A Jinja2 environment.
    :param template: A Jinja2 template string.
    :returns: A tuple of (assigned_variables, template_variables) where:
        - assigned_variables: Variables assigned within the template (e.g., via {% set %})
        - template_variables: All undeclared variables used in the template
    """
    jinja2_ast = env.parse(template)
    template_variables = meta.find_undeclared_variables(jinja2_ast)
    assigned_variables = _collect_assigned_variables(jinja2_ast)
    return assigned_variables, template_variables


def _extract_prompt_variables(env: Environment, template: str, *, runtime: bool = False) -> list[str]:
    """Keep the original input sockets at initialization, but check external reads in runtime templates."""
    if not runtime:
        assigned, referenced = _extract_template_variables_and_assignments(env=env, template=template)
        return list(referenced - assigned)

    ast = env.parse(template)
    referenced = meta.find_undeclared_variables(ast)
    # Jinja tracks reads before assignments, but also reports names assigned in every
    # branch of an if as undeclared. Only disambiguate those conditional templates.
    if ast.find(nodes.If) is None:
        return list(referenced)
    # Jinja marks each name in a nested unpacking target as a store. Macro
    # declarations bind their name directly on the macro node.
    bindings = {node.name for node in ast.find_all(nodes.Name) if node.ctx == "store"}
    bindings.update(macro.name for macro in ast.find_all(nodes.Macro))
    ambiguous = referenced & bindings
    if ambiguous:
        inputs = _reads_before_assignment(ast, ambiguous)
        return list((referenced - ambiguous) | inputs)
    return list(referenced)


def _reads_before_assignment(ast: nodes.Template, names: set[str]) -> set[str]:
    """Find names read on a path where the template has not yet bound them."""
    inputs: set[str] = set()
    top_level: set[str] = set()
    pending_macros: dict[str, nodes.Macro] = {}

    def visit_body(body: Iterable[nodes.Node], bound: set[str]) -> set[str]:
        scope = bound.copy()
        for statement in body:
            visit(statement, scope)
        return scope

    def visit(node: nodes.Node, bound: set[str]) -> None:
        if isinstance(node, nodes.Name):
            # Check a top-level macro against the bindings at its first use. Popping
            # it first prevents recursive calls from revisiting the same body.
            if node.ctx == "load" and node.name in pending_macros:
                visit_body(pending_macros.pop(node.name).iter_child_nodes(), top_level)
            if node.ctx == "load" and node.name in names and node.name not in bound:
                inputs.add(node.name)
            elif node.ctx in ("store", "param"):
                bound.add(node.name)
        elif isinstance(node, nodes.Assign):
            # The right-hand side reads the old value before the target is bound.
            visit(node.node, bound)
            visit(node.target, bound)
        elif isinstance(node, (nodes.AssignBlock, nodes.FilterBlock)):
            scope = visit_body(node.body, bound)
            if node.filter is not None:
                visit(node.filter, scope)
            if isinstance(node, nodes.AssignBlock):
                visit(node.target, bound)
        elif isinstance(node, nodes.If):
            branches = (node, *node.elif_)
            visit_body((branch.test for branch in branches), bound)
            scopes = [visit_body(branch.body, bound) for branch in branches]
            scopes.append(visit_body(node.else_, bound))
            bound.update(set.intersection(*scopes))
        elif isinstance(node, nodes.For):
            visit(node.iter, bound)
            scope = bound.copy()
            visit(node.target, scope)
            if node.test is not None:
                visit(node.test, scope)
            visit_body(node.body, scope)
            visit_body(node.else_, bound)
        elif isinstance(node, nodes.With):
            visit_body(node.values, bound)
            scope = visit_body(node.targets, bound)
            visit_body(node.body, scope)
        else:
            if isinstance(node, nodes.Macro):
                bound.add(node.name)
                if bound is top_level:
                    pending_macros[node.name] = node
                    return
            if isinstance(node, (nodes.Macro, nodes.CallBlock, nodes.Scope, nodes.Block)):
                bound = bound.copy()
            for child in node.iter_child_nodes():
                visit(child, bound)

    visit(ast, top_level)
    return inputs
