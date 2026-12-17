# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

_SKILL = Path(__file__).resolve().parents[2] / "skills" / "langchain-to-haystack"
_spec = importlib.util.spec_from_file_location("check_spec", _SKILL / "scripts" / "check_spec.py")
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
# The script defines dataclasses, and `dataclasses` looks the module up by its name while the script is executed.
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
check_text = _module.check_text
main = _module.main

_SCHEMA = json.loads((_SKILL / "assets" / "spec-0.1.schema.json").read_text(encoding="utf-8"))
_EXAMPLES = sorted((_SKILL / "references" / "spec-examples").glob("*.md"))
assert _EXAMPLES

_HEADER = """\
---
spec: "0.1"
type: agent
name: order-helper
summary: Answers questions about orders and opens tickets.
tags: [support, chat]
---
"""

_BODY = """\
# Order helper

## Use case

Answer customers' questions about their orders in chat.

## User scenarios

### Look up an order

A customer asks about an order by its number.

- **E1**
  - Given: order 4711 has been shipped.
  - Input: "Where is my order 4711?"
  - Expected: the agent replies that order 4711 has been shipped.

### Open a ticket

A customer reports a problem the agent can't solve.

- **E2**
  - Input: "My order arrived damaged."
  - Expected: the agent opens a ticket (T2) and replies with the ticket ID.

## Requirements

- **R1** The agent must look up an order (T1) before it answers a question about it.
- **R2** When a tool fails, the agent must tell the customer.
- **R3** If the order number is missing, the agent must ask for it.

## Inputs and outputs

- Input: one chat message per turn.
- Output: a free-text answer.

## Execution logic

1. **Read the message**: Find the order number in the message.
2. **Answer**: Look the order up (T1) and answer with the chat model (D1).

## Tools, data, and integrations

- **T1** Look up the status of an order.
  - Type: tool
  - Name: `lookup_order`
- **T2** Open a ticket in the ticket system.
  - Type: mcp-server
  - Location: `https://tickets.example.com/mcp`
  - Secret: `TICKETS_TOKEN`

## Technical decisions

- **D1** Chat model: GPT-5.4 mini.
- **D2** Model calls per run: at most 12.

## Open questions

- **Q1** Should the agent keep the full history? Default: full history.
"""

_SPEC = _HEADER + _BODY

_USE_CASE = "## Use case\n\nAnswer customers' questions about their orders in chat.\n\n"
_INPUTS_AND_OUTPUTS = "## Inputs and outputs\n\n- Input: one chat message per turn.\n- Output: a free-text answer.\n\n"
_SECOND_EXAMPLE = (
    '- **E2**\n  - Input: "My order arrived damaged."\n'
    "  - Expected: the agent opens a ticket (T2) and replies with the ticket ID.\n"
)

# The same spec as if a coding agent had written it from the code in `_write_code`.
_LABELS = {
    "  - Expected: the agent replies that order 4711 has been shipped.": " [source: tests/test_agent.py:3]",
    "  - Expected: the agent opens a ticket (T2) and replies with the ticket ID.": " [inferred]",
    "- **R1** The agent must look up an order (T1) before it answers a question about it.": " [source: app/agent.py:5]",
    "- **R2** When a tool fails, the agent must tell the customer.": " [inferred]",
    "- **R3** If the order number is missing, the agent must ask for it.": " [source: app/agent.py:7, app/tools.py:2]",
    "- **T1** Look up the status of an order.": " [source: app/tools.py:1]",
    "- **T2** Open a ticket in the ticket system.": " [source: app/tools.py:6]",
    "- **D1** Chat model: GPT-5.4 mini.": " [source: app/agent.py:12]",
    "- **D2** Model calls per run: at most 12.": " [source: app/agent.py:13-14]",
}


def _changed(old: str, new: str, spec: str = _SPEC) -> str:
    assert old in spec
    return spec.replace(old, new, 1)


def _labelled_spec() -> str:
    spec = _SPEC
    for line, label in _LABELS.items():
        spec = _changed(line, line + label, spec)
    return spec


def _write_code(root: Path) -> None:
    for path, line_count in (("app/agent.py", 20), ("app/tools.py", 10), ("tests/test_agent.py", 5)):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("pass\n" * line_count, encoding="utf-8")


def _codes(text: str) -> list[str]:
    return [finding.code for finding in check_text(text)]


class TestValidSpecs:
    def test_spec_with_all_sections_has_no_findings(self):
        assert check_text(_SPEC) == []

    def test_example_in_the_format_description_has_no_findings(self):
        description = (_SKILL / "references" / "spec-format.md").read_text(encoding="utf-8")
        example = re.search(r"^````markdown\n(.*?)^````$", description, flags=re.DOTALL | re.MULTILINE)
        assert example is not None
        assert check_text(example.group(1)) == []

    @pytest.mark.parametrize("path", _EXAMPLES, ids=lambda path: path.name)
    def test_example_spec_has_no_findings(self, path):
        assert check_text(path.read_text(encoding="utf-8"), path=str(path)) == []

    def test_example_specs_are_listed_in_the_format_description(self):
        description = (_SKILL / "references" / "spec-format.md").read_text(encoding="utf-8")
        listed = sorted(re.findall(r"\]\(spec-examples/([a-z0-9-]+\.md)\)", description))
        assert listed == [path.name for path in _EXAMPLES]

    @pytest.mark.parametrize("name", ["deep-research-agent.md", "deep-research-researcher.md"])
    def test_example_written_from_code_has_a_label_on_every_statement(self, name, tmp_path):
        example = (_SKILL / "references" / "spec-examples" / name).read_text(encoding="utf-8")
        # The code that the labels point to is in another repository, so only the missing files are reported.
        findings = check_text(example, from_code=True, final=True, root=tmp_path)
        assert {finding.code for finding in findings} == {"source-missing"}

    @pytest.mark.parametrize(
        "old, new",
        [
            pytest.param("tags: [support, chat]", "tags:\n  - support\n  - chat", id="tags as a block list"),
            pytest.param("name: order-helper", "name: 'order-helper'", id="value in single quotes"),
            pytest.param("tags: [support, chat]", "# a comment\ntags: []", id="comment and empty list"),
            pytest.param("type: agent", "type: agent  # the kind of spec", id="comment after a value"),
            pytest.param("summary: Answers", "summary: >\n  Answers", id="summary as a block"),
            pytest.param(
                "tags: [support, chat]",
                "category: agents\nindustries: [legal]\nowner:\n  team: support\n  mail: a@example.com",
                id="fields that a platform adds",
            ),
            pytest.param(
                "- **R1** The agent must look up an order (T1) before it answers a question about it.",
                "- **R1** The agent must look up an order (T1)\n  before it answers a question about it.",
                id="requirement on two lines",
            ),
            pytest.param("1. **Read the message**:", "1. **Read the message** (`parse_input`):", id="step type"),
            pytest.param(
                "Default: full history.",
                "Default: full history.\n  - A summary: the agent makes one more model call per turn (D2).",
                id="other answers below a question",
            ),
            pytest.param(
                "Answer customers' questions about their orders in chat.",
                "Answer customers' questions.\n\n```text\n## Not a section\n- **R9** not a requirement\n```",
                id="heading and bullet inside a code block",
            ),
            pytest.param(
                "the agent must tell the customer.",
                "the agent must tell the customer. [source: src/T5/model.py:3]",
                id="path in a label that looks like a reference",
            ),
            pytest.param("the agent must ask for it.", "the agent must ask at the D7 desk.", id="D7 without brackets"),
        ],
    )
    def test_allowed_variants_have_no_findings(self, old, new):
        assert check_text(_changed(old, new)) == []


class TestHeader:
    @pytest.mark.parametrize(
        "old, new, code, message",
        [
            ("type: agent\n", "", "header-required", "the header has no 'type'"),
            ('spec: "0.1"', 'spec: "0.2"', "header-spec", '\'spec\' has to be "0.1", found "0.2"'),
            ('spec: "0.1"', "spec: 0.1", "header-spec", "'spec' has to be text, but YAML reads its value as a number"),
            ("type: agent", "type: pipeline", "header-type", "'type' has to be one of agent, workflow, index"),
            ("type: agent", "type: yes", "header-type", "YAML reads its value as yes or no"),
            (
                "name: order-helper",
                "name: Order_Helper",
                "header-name",
                "'name' is not valid, found 'Order_Helper'. Expected: A short name in lowercase with hyphens.",
            ),
            ("name: order-helper", "name: 2026-12-09", "header-name", "YAML reads its value as a date"),
            ("summary: Answers", "summary: " + "a" * 200 + " Answers", "header-summary", "shorten it to 200 or fewer"),
            (
                "summary: Answers questions about orders and opens tickets.",
                "summary:",
                "header-summary",
                "'summary' is empty: give it a value",
            ),
            (
                "summary: Answers questions about orders and opens tickets.",
                "summary: [a, b]",
                "header-summary",
                "has to be one piece of text, not a list",
            ),
            (
                "summary: Answers",
                "summary: Order helper: answers",
                "header-syntax",
                "the header is not valid YAML: mapping values are not allowed here. If a value has ': ' or ' #'",
            ),
            ("tags: [support, chat]", "tags: support", "header-tags", "'tags' has to be a list, such as"),
            (
                "tags: [support, chat]",
                "tags: [support, 2]",
                "header-tags",
                "an entry of 'tags' has to be text, but YAML reads its value as a number",
            ),
            ("tags: [support, chat]", "tags: [2026-12-09]", "header-tags", "YAML reads its value as a date"),
            ("tags: [support, chat]", "source: 12", "header-source", "'source' has to be text"),
            ("type: agent\n", "type: agent\ntype: agent\n", "header-duplicate", "'type' is in the header twice"),
            ("tags: [support, chat]", "just some words", "header-syntax", "the header is not valid YAML"),
        ],
    )
    def test_invalid_header_is_reported(self, old, new, code, message):
        findings = check_text(_changed(old, new))
        assert [finding.code for finding in findings] == [code]
        assert findings[0].level == "error"
        assert message in findings[0].message

    def test_missing_header_is_reported(self):
        assert _codes(_BODY) == ["header-missing"]

    def test_empty_header_is_reported_field_by_field(self):
        findings = check_text("---\n---\n" + _BODY)
        assert [finding.code for finding in findings] == ["header-required"] * 4
        assert [finding.message.split("'")[1] for finding in findings] == ["spec", "type", "name", "summary"]

    def test_header_that_is_not_a_list_of_keys_is_reported(self):
        findings = check_text("---\n- spec\n- type\n---\n" + _BODY)
        assert [finding.code for finding in findings] == ["header-syntax"]
        assert "lines of the form 'key: value'" in findings[0].message

    def test_header_without_closing_line_is_reported(self):
        assert _codes(_changed("tags: [support, chat]\n---\n", "tags: [support, chat]\n")) == ["header-missing"]

    def test_file_name_that_differs_from_name_is_a_warning(self):
        findings = check_text(_SPEC, path="specs/helper.md")
        assert [(finding.level, finding.code) for finding in findings] == [("warning", "header-file-name")]
        assert "rename the file to 'order-helper.md'" in findings[0].message
        assert check_text(_SPEC, path="specs/order-helper.md") == []


class TestHeaderSchema:
    def test_schema_is_a_valid_json_schema(self):
        Draft202012Validator.check_schema(_SCHEMA)

    @pytest.mark.parametrize(
        "header",
        [
            pytest.param(_HEADER, id="all fields"),
            pytest.param(
                '---\nspec: "0.1"\ntype: workflow\nname: rag-chat\nsummary: "Chat: with files."\n---\n', id="quoted"
            ),
            pytest.param(_HEADER.replace("---\n", "---\nsource: app/agent.py\ncategory: chat\n", 1), id="more fields"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags:\n  - support"), id="block list"),
            pytest.param(_HEADER.replace('spec: "0.1"', "spec: 0.1"), id="spec as a number"),
            pytest.param(_HEADER.replace('spec: "0.1"', 'spec: "1.0"'), id="other format version"),
            pytest.param(_HEADER.replace("type: agent", "type: pipeline"), id="unknown type"),
            pytest.param(_HEADER.replace("type: agent\n", ""), id="no type"),
            pytest.param(_HEADER.replace("name: order-helper", "name: Order Helper"), id="name with capitals"),
            pytest.param(_HEADER.replace("name: order-helper", "name: 4711"), id="name as a number"),
            pytest.param(_HEADER.replace("summary: Answers", "summary: " + "a" * 200), id="long summary"),
            pytest.param(_HEADER.replace("summary: Answers", "summary: Helper: answers"), id="colon in summary"),
            pytest.param(_HEADER.replace("summary: Answers", "summary: yes"), id="summary as yes"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: support"), id="tags as text"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [support, 2]"), id="number in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "source: [a, b]"), id="source as a list"),
            pytest.param(_HEADER.replace("type: agent", "type: agent # a comment"), id="comment after a value"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [a, b] # note"), id="comment after a list"),
            pytest.param(
                _HEADER.replace("summary: Answers questions about orders and opens tickets.", 'summary: "A." # note'),
                id="comment after a quoted value",
            ),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [2026-12-09]"), id="date in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [0x1F]"), id="hex number in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [1:30]"), id="sexagesimal number in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [.inf]"), id="infinity in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [012]"), id="octal number in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags: [y, n]"), id="y and n in tags"),
            pytest.param(_HEADER.replace("tags: [support, chat]", "tags:"), id="tags without a value"),
            pytest.param(_HEADER.replace("tags: [support, chat]", 'tags: ["", a]'), id="empty tag"),
            pytest.param(_HEADER.replace("name: order-helper", "name: 2026-12-09"), id="name as a date"),
            pytest.param(_HEADER.replace("summary: Answers", "summary: 2026-12-09 Answers"), id="summary with a date"),
            pytest.param(_HEADER.replace("summary: Answers", "summary: >\n  Answers"), id="summary as a block"),
            pytest.param(
                _HEADER.replace("summary: Answers questions about orders and opens tickets.", 'summary: ""'),
                id="empty summary",
            ),
            pytest.param(_HEADER.replace('spec: "0.1"', "spec: '0.1'"), id="spec in single quotes"),
            pytest.param("---\n- spec\n- type\n---\n", id="header that is a list"),
            pytest.param("---\n---\n", id="empty header"),
        ],
    )
    def test_checker_and_schema_accept_the_same_headers(self, header):
        try:
            accepted_by_schema = Draft202012Validator(_SCHEMA).is_valid(yaml.safe_load(header.split("---\n")[1]))
        except yaml.YAMLError:
            accepted_by_schema = False
        accepted_by_checker = not any(code.startswith("header-") for code in _codes(header + _BODY))
        assert accepted_by_checker == accepted_by_schema


class TestSections:
    @pytest.mark.parametrize(
        "spec, code, message",
        [
            pytest.param(_changed("# Order helper\n", ""), "title-missing", "add a line '# <Title>'", id="no title"),
            pytest.param(
                _SPEC + "\n## Notes\n\nSome notes.\n",
                "section-unknown",
                "'## Notes' is not a section of the format",
                id="unknown section",
            ),
            pytest.param(
                _SPEC + "\n## Open questions\n\n- **Q1** Why? Default: no.\n",
                "section-duplicate",
                "'## Open questions' is there twice",
                id="section twice",
            ),
            pytest.param(
                _changed(_INPUTS_AND_OUTPUTS, ""),
                "section-missing",
                "'## Inputs and outputs' is missing",
                id="required section missing",
            ),
            pytest.param(
                _changed(_USE_CASE, "") + "\n" + _USE_CASE,
                "section-order",
                "write them as Use case > User scenarios",
                id="sections out of order",
            ),
            pytest.param(
                _changed("Answer customers' questions about their orders in chat.\n", ""),
                "section-empty",
                "'## Use case' is empty",
                id="empty use case",
            ),
            pytest.param(
                _changed("- **Q1** Should the agent keep the full history? Default: full history.\n", ""),
                "section-empty",
                "'## Open questions' is empty: remove it or add entries",
                id="empty optional section",
            ),
            pytest.param(
                _changed("## Inputs and outputs\n", "### Notes\n\nSome notes.\n\n## Inputs and outputs\n"),
                "heading-unexpected",
                "only '## User scenarios' has '###' headings: remove '### Notes'",
                id="heading below a section that has none",
            ),
        ],
    )
    def test_wrong_structure_is_reported(self, spec, code, message):
        findings = check_text(spec)
        assert [finding.code for finding in findings] == [code]
        assert message in findings[0].message


class TestEntries:
    @pytest.mark.parametrize(
        "old, new, code, message",
        [
            ("A customer asks about an order by its number.\n", "", "scenario-description", "has no description"),
            (_SECOND_EXAMPLE, "", "scenario-example", "add '- **E2**' with Input and Expected"),
            ("- **E2**", "- **E3**", "E-label", "expected E2, found E3"),
            ("- **E1**", "- Example", "E-label", "write **E1** in front of the text"),
            (
                "  - Expected: the agent replies that order 4711 has been shipped.\n",
                "",
                "example-line",
                "no 'Expected:'",
            ),
            ("  - Given: order 4711", "  - Note: order 4711", "example-line", "reads 'Given: ...', 'Input: ...'"),
            ("The agent must look up", "The agent should look up", "requirement-form", "'The agent must ...'"),
            ("the agent must tell", "the workflow must tell", "requirement-form", "'When ..., the agent must ...'"),
            ("- **R2**", "- **R5**", "R-label", "expected R2, found R5"),
            ("- **R3** If", "- If", "R-label", "write **R3** in front of the text"),
            ("- Output: a free-text answer.\n", "", "io-missing", "add '- Output: ...'"),
            ("2. **Answer**", "3. **Answer**", "step-number", "this one should be 2"),
            ("1. **Read the message**: Find", "1. Read the message. Find", "step-form", "'**Name**: what happens'"),
            ("  - Type: tool\n", "", "tool-type", "needs a 'Type:' line with one of tool, mcp-server"),
            ("  - Type: tool", "  - Type: function", "tool-type", "needs a 'Type:' line with one of tool, mcp-server"),
            ("  - Name: `lookup_order`", "  - Access: read-only", "tool-line", "reads 'Type: ...', 'Name: ...'"),
            ("  - Type: tool", "  - Type: agent", "tool-location", "needs a 'Location:' line"),
            ("`TICKETS_TOKEN`", "`sk-live-123456`", "tool-secret", "never the secret"),
            (
                "- **T1** Look up the status of an order.",
                "- **T1**",
                "tool-purpose",
                "one sentence that says what it is",
            ),
            (
                "- **D2** Model calls per run: at most 12.",
                "- **D2** At most 12 calls.",
                "decision-form",
                "Name: decision",
            ),
            ("- **D2**", "- **D3**", "D-label", "expected D2, found D3"),
            (" Default: full history.", "", "question-default", "add 'Default: ...'"),
            ("opens a ticket (T2)", "opens a ticket (T9)", "reference-missing", "has no entry T9"),
            ("with the chat model (D1)", "with the chat model (D9)", "reference-missing", "has no entry D9"),
        ],
    )
    def test_wrong_entry_is_reported(self, old, new, code, message):
        findings = check_text(_changed(old, new))
        assert [finding.code for finding in findings] == [code]
        assert findings[0].level == "error"
        assert message in findings[0].message

    def test_scenarios_without_headings_are_reported(self):
        spec = _changed("### Look up an order\n", "")
        spec = _changed("### Open a ticket\n", "", spec)
        assert _codes(spec) == ["scenario-missing"]

    def test_requirements_without_entries_are_reported(self):
        spec = _SPEC
        for line in list(_LABELS)[2:5]:
            spec = _changed(line + "\n", "", spec)
        assert _codes(spec) == ["section-empty"]

    def test_finding_points_to_the_line_of_the_entry(self):
        findings = check_text(_changed("- **R2**", "- **R5**"))
        assert _SPEC.splitlines()[findings[0].line - 1].startswith("- **R2**")


class TestFromCode:
    def test_labelled_spec_with_existing_sources_has_no_findings(self, tmp_path):
        _write_code(tmp_path)
        assert check_text(_labelled_spec(), from_code=True, root=tmp_path) == []

    def test_labels_are_not_required_by_default(self, tmp_path):
        assert check_text(_labelled_spec(), root=tmp_path) == []

    @pytest.mark.parametrize(
        "line, what",
        [
            (
                "  - Expected: the agent opens a ticket (T2) and replies with the ticket ID.",
                "the 'Expected:' line of E2",
            ),
            ("- **R2** When a tool fails, the agent must tell the customer.", "R2"),
            ("- **T1** Look up the status of an order.", "T1"),
            ("- **D2** Model calls per run: at most 12.", "D2"),
        ],
    )
    def test_missing_label_is_reported(self, tmp_path, line, what):
        _write_code(tmp_path)
        findings = check_text(_changed(line + _LABELS[line], line, _labelled_spec()), from_code=True, root=tmp_path)
        assert [finding.code for finding in findings] == ["label-missing"]
        assert f"{what} has no label: end it with [source: path:line], or with [inferred]" in findings[0].message

    @pytest.mark.parametrize(
        "label, code, message",
        [
            ("[source: app/missing.py:1]", "source-missing", "the source 'app/missing.py' doesn't exist below"),
            ("[source: app/agent.py:99]", "source-line", "'app/agent.py' has 20 lines"),
            ("[source: app/agent.py:9-7]", "source-line", "points outside the file"),
            ("[source: app/agent.py:0]", "source-line", "points outside the file"),
            ("[source: app/agent.py]", "label-form", "write path:line or path:first-last"),
            ("[source: ../app/agent.py:5]", "label-form", "has to be a path below the root of the repository"),
            ("[source: /app/agent.py:5]", "label-form", "has to be a path below the root of the repository"),
            ("[source: ..\\app\\agent.py:5]", "label-form", "has to be a path below the root of the repository"),
        ],
    )
    def test_wrong_source_is_reported(self, tmp_path, label, code, message):
        _write_code(tmp_path)
        findings = check_text(
            _changed("[source: app/agent.py:5]", label, _labelled_spec()), from_code=True, root=tmp_path
        )
        assert [finding.code for finding in findings] == [code]
        assert message in findings[0].message


class TestFinal:
    def test_open_questions_are_reported(self):
        findings = check_text(_SPEC, final=True)
        assert [finding.code for finding in findings] == ["open-questions"]
        assert "delete this section before anything is built" in findings[0].message

    def test_spec_without_open_questions_has_no_findings(self):
        spec = _SPEC[: _SPEC.index("## Open questions")]
        assert check_text(spec, final=True) == []


class TestWithoutItsPackages:
    @pytest.mark.parametrize("package", ["yaml", "jsonschema"])
    def test_command_line_says_how_to_get_them_and_exits_with_two(self, tmp_path, capsys, monkeypatch, package):
        monkeypatch.setattr(_module, package, None)
        path = tmp_path / "order-helper.md"
        path.write_text(_SPEC, encoding="utf-8")
        assert main([str(path)]) == 2
        assert "check_spec.py needs PyYAML and jsonschema" in capsys.readouterr().err

    def test_check_text_raises(self, monkeypatch):
        monkeypatch.setattr(_module, "jsonschema", None)
        with pytest.raises(RuntimeError, match="check_spec.py needs PyYAML and jsonschema"):
            check_text(_SPEC)


class TestCommandLine:
    def test_valid_file_exits_with_zero(self, tmp_path, capsys):
        path = tmp_path / "order-helper.md"
        path.write_text(_SPEC, encoding="utf-8")
        assert main([str(path)]) == 0
        assert capsys.readouterr().out == "1 spec(s) checked: 0 error(s), 0 warning(s)\n"

    def test_error_is_printed_with_path_and_line_and_exits_with_one(self, tmp_path, capsys):
        path = tmp_path / "order-helper.md"
        path.write_text(_changed("- **R2**", "- **R5**"), encoding="utf-8")
        assert main([str(path)]) == 1
        output = capsys.readouterr().out.splitlines()
        line = _SPEC.splitlines().index("- **R2** When a tool fails, the agent must tell the customer.") + 1
        assert output[0] == f"{path}:{line}: error [R-label] the labels run R1, R2, ...: expected R2, found R5"
        assert output[1] == "1 spec(s) checked: 1 error(s), 0 warning(s)"

    def test_warning_exits_with_zero(self, tmp_path, capsys):
        path = tmp_path / "helper.md"
        path.write_text(_SPEC, encoding="utf-8")
        assert main([str(path)]) == 0
        assert capsys.readouterr().out.splitlines()[-1] == "1 spec(s) checked: 0 error(s), 1 warning(s)"

    def test_missing_file_exits_with_one(self, tmp_path, capsys):
        assert main([str(tmp_path / "missing.md")]) == 1
        assert "error [file-missing] the file doesn't exist" in capsys.readouterr().out

    def test_json_output_lists_the_findings(self, tmp_path, capsys):
        path = tmp_path / "order-helper.md"
        path.write_text(_SPEC, encoding="utf-8")
        assert main(["--final", "--json", str(path)]) == 1
        assert json.loads(capsys.readouterr().out) == [
            {
                "path": str(path),
                "line": _SPEC.splitlines().index("## Open questions") + 1,
                "level": "error",
                "code": "open-questions",
                "message": "the spec still has open questions: get the answers, write them into the spec and delete "
                "this section before anything is built",
            }
        ]

    def test_from_code_reads_sources_below_root(self, tmp_path, capsys):
        _write_code(tmp_path)
        path = tmp_path / "order-helper.md"
        path.write_text(_labelled_spec(), encoding="utf-8")
        assert main(["--from-code", "--root", str(tmp_path), str(path)]) == 0
        assert main(["--from-code", "--root", str(tmp_path / "app"), str(path)]) == 1
        assert "error [source-missing]" in capsys.readouterr().out
