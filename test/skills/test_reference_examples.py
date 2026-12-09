# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib
import re
from pathlib import Path

import pytest

_SKILL = Path(__file__).resolve().parents[2] / "skills" / "langchain-to-haystack"
_PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", flags=re.DOTALL | re.MULTILINE)


def _python_examples() -> dict[str, str]:
    """Return the Python code blocks of the skill's Markdown files, each by its file and line."""
    examples = {}
    for path in sorted(_SKILL.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for block in _PYTHON_BLOCK.finditer(text):
            line = text.count("\n", 0, block.start()) + 1
            examples[f"{path.relative_to(_SKILL)}:{line}"] = block.group(1)
    return examples


_EXAMPLES = _python_examples()
assert _EXAMPLES


class TestPythonExamples:
    @pytest.mark.parametrize("code", _EXAMPLES.values(), ids=_EXAMPLES.keys())
    def test_example_is_valid_python(self, code):
        ast.parse(code)

    @pytest.mark.parametrize("code", _EXAMPLES.values(), ids=_EXAMPLES.keys())
    def test_haystack_names_that_example_imports_exist(self, code):
        # Only imports from `haystack` are checked. Integration packages are not installed in the test environment.
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "haystack":
                module = importlib.import_module(node.module)
                missing = [alias.name for alias in node.names if not hasattr(module, alias.name)]
                assert not missing, f"`{node.module}` has no {missing}"

    def test_examples_import_from_haystack(self):
        imported = {
            node.module
            for code in _EXAMPLES.values()
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "haystack"
        }
        assert "haystack.components.agents" in imported
