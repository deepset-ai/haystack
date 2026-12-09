# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Check spec files against the spec format 0.1, which is described in ``references/spec-format.md``.

Usage: python check_spec.py [--from-code] [--root DIR] [--final] [--json] SPEC.md [SPEC.md ...]

Each finding is printed as ``path:line: level [code] message``. The exit code is 1 if there is at
least one error and 0 otherwise. A warning doesn't change the exit code.

``--from-code`` is for a spec that was written from existing code. Every requirement, tool entry,
decision and example then has to end with ``[source: path:line]`` or ``[inferred]``, and every
source has to exist below ``--root``.

``--final`` is for a spec that is about to be built from. It must not have open questions.

The script uses only the standard library and runs on Python 3.9 and later, so that a coding agent
can run it in any project.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath

_SPEC_VERSION = "0.1"
_TYPES = ("agent", "workflow", "index")
_SECTIONS = (
    "Use case",
    "User scenarios",
    "Requirements",
    "Inputs and outputs",
    "Execution logic",
    "Tools, data, and integrations",
    "Technical decisions",
    "Open questions",
)
_REQUIRED_SECTIONS = _SECTIONS[:4]
_OPTIONAL_LISTS = _SECTIONS[5:]
_ENTRY_TYPES = ("tool", "mcp-server", "agent", "skill", "data-source", "system")
_MAX_SUMMARY_LENGTH = 200

_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_HEADER_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):(?:[ \t]+(.*))?$")
_HEADER_LIST_ITEM = re.compile(r"^\s*-\s+(.*)$")
_INLINE_LIST_ITEM = re.compile(r"\"[^\"]*\"|'[^']*'|[^,]+")
# Values that YAML reads as a number, a truth value or nothing when they are not quoted.
_YAML_NOT_TEXT = re.compile(r"^([-+]?(\d[\d_]*)?\.?\d+([eE][-+]?\d+)?|true|false|yes|no|on|off|null|~)$", re.IGNORECASE)

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_BULLET = re.compile(r"^(\s*)(?:[-*+]|(\d+)[.)])\s+(.*)$")
_ENTRY = re.compile(r"^\*\*([A-Z])(\d+)\*\*(?:\s+(.*))?$")
_STEP = re.compile(r"^\*\*.+?\*\*(\s*\(`[^`]+`\))?\s*:\s*\S")
_EXAMPLE_LINE = re.compile(r"^(Given|Input|Expected):\s*(.*)$")
_TOOL_LINE = re.compile(r"^(Type|Name|Location|Secret):\s*(.*)$")
_DECISION = re.compile(r"^([^:]+?):\s*(\S.*)$")
_DEFAULT = re.compile(r"\bDefault:\s*\S")
_SECRET_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")

_TRAILING_LABEL = re.compile(r"\s*\[(inferred|source:[^\]]*)\]\s*$")
_ANY_LABEL = re.compile(r"\[(?:inferred|source:[^\]]*)\]")
_SOURCE = re.compile(r"^(?P<path>[^:]+):(?P<first>\d+)(?:-(?P<last>\d+))?$")
_PARENTHESES = re.compile(r"\(([^()]*)\)")
_REFERENCE = re.compile(r"\b([TD]\d+)\b")


@dataclass
class Finding:
    """One problem in a spec file."""

    path: str
    line: int
    level: str
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.level} [{self.code}] {self.message}"


@dataclass
class _Report:
    path: str
    findings: list[Finding] = field(default_factory=list)

    def error(self, line: int, code: str, message: str) -> None:
        self.findings.append(Finding(path=self.path, line=line, level="error", code=code, message=message))

    def warning(self, line: int, code: str, message: str) -> None:
        self.findings.append(Finding(path=self.path, line=line, level="warning", code=code, message=message))


@dataclass
class _HeaderField:
    line: int
    # A piece of text, a list of texts, or None for anything else, such as a nested block.
    value: str | list[str] | None = None
    # Why YAML would read the value differently from the way it is written, if it would.
    problem: str | None = None


@dataclass
class _Item:
    line: int
    text: str
    number: int | None = None
    children: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class _Section:
    name: str
    line: int
    lines: list[tuple[int, str]] = field(default_factory=list)
    scenarios: list[_Section] = field(default_factory=list)

    def all_lines(self) -> list[tuple[int, str]]:
        return self.lines + [line for scenario in self.scenarios for line in scenario.lines]


def _read_scalar(raw: str) -> tuple[str, str | None]:
    """
    Read one header value.

    The header is YAML, but this script has no YAML parser. So it accepts only values that YAML is sure to read as
    the same text, and reports every other value with a reason.

    :returns: The text of the value, and the reason why YAML would read it differently, if it would.
    """
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        inner = raw[1:-1]
        if raw[0] == '"':
            if re.search(r'(?<!\\)"', inner):
                return inner, 'has a double quote inside the quotes: write it as \\"'
            return inner.replace('\\"', '"').replace("\\\\", "\\"), None
        if "'" in inner.replace("''", ""):
            return inner, "has a single quote inside the quotes: put the value in double quotes"
        return inner.replace("''", "'"), None
    if (raw and raw[0] in "[]{}*&!|>'\"%@`,?-") or ": " in raw or " #" in raw or raw.endswith(":"):
        return raw, "has to be in double quotes, because YAML reads some of its characters in a special way"
    if _YAML_NOT_TEXT.match(raw):
        return raw, "has to be in double quotes, because YAML reads it as a number or as yes/no without them"
    return raw, None


def _read_header_value(raw: str) -> _HeaderField:
    if raw.startswith("[") and raw.endswith("]"):
        scalars = [_read_scalar(item) for item in _INLINE_LIST_ITEM.findall(raw[1:-1]) if item.strip()]
        problems = [problem for _, problem in scalars if problem]
        return _HeaderField(line=0, value=[text for text, _ in scalars], problem=problems[0] if problems else None)
    if raw[:1] in "|>":
        return _HeaderField(line=0, value=None)
    text, problem = _read_scalar(raw)
    return _HeaderField(line=0, value=text, problem=problem)


def _parse_header(lines: list[str], report: _Report) -> tuple[dict[str, _HeaderField], int] | None:
    """
    Read the header between the two ``---`` lines. The first line has to be the opening ``---``.

    :returns: The header fields and the index of the first line of the body, or None if the header has no end.
    """
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        report.error(1, "header-missing", "the header has no closing '---' line")
        return None

    fields: dict[str, _HeaderField] = {}
    current: _HeaderField | None = None
    for index in range(1, end):
        raw, number = lines[index], index + 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw[0] in " \t-" and current is not None:
            _continue_header_field(current, raw)
            continue
        match = _HEADER_KEY.match(raw)
        if not match:
            report.error(number, "header-syntax", "can't read this header line: write it as 'key: value'")
            current = None
            continue
        key, value = match.group(1), (match.group(2) or "").strip()
        if key in fields:
            report.error(number, "header-duplicate", f"'{key}' is in the header twice: keep one")
        current = _read_header_value(value) if value else _HeaderField(line=0, value="")
        current.line = number
        fields[key] = current
    return fields, end + 1


def _continue_header_field(current: _HeaderField, raw: str) -> None:
    """Add a line below a header key to its value: an item of a block list, or something this script doesn't read."""
    item = _HEADER_LIST_ITEM.match(raw)
    if item and (current.value == "" or isinstance(current.value, list)):
        text, problem = _read_scalar(item.group(1))
        current.value = [*current.value, text] if isinstance(current.value, list) else [text]
        current.problem = current.problem or problem
    else:
        current.value = None


def _parse_body(lines: list[str], start: int) -> tuple[int | None, list[_Section]]:
    """
    Split the body into its ``##`` sections. Text inside code blocks is skipped.

    :returns: The line of the ``#`` title, or None if there is none, and the sections.
    """
    title_line: int | None = None
    sections: list[_Section] = []
    target: _Section | None = None
    fence: str | None = None
    for index in range(start, len(lines)):
        raw, number = lines[index], index + 1
        fence_match = _FENCE.match(raw)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0] and len(fence_match.group(1)) >= len(fence):
                fence = None
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading = _HEADING.match(raw)
        if heading and len(heading.group(1)) == 1:
            title_line = title_line or number
        elif heading and len(heading.group(1)) == 2:
            target = _Section(name=heading.group(2), line=number)
            sections.append(target)
        elif heading and sections:
            target = _Section(name=heading.group(2), line=number)
            sections[-1].scenarios.append(target)
        elif target is not None:
            target.lines.append((number, raw))
    return title_line, sections


def _items(lines: list[tuple[int, str]]) -> list[_Item]:
    """Read the list items of a section. An indented bullet below an item is one of its children."""
    items: list[_Item] = []
    after_blank = False
    for number, raw in lines:
        if not raw.strip():
            after_blank = True
            continue
        bullet = _BULLET.match(raw)
        indented = raw[0] in " \t"
        if bullet and (len(bullet.group(1).expandtabs(4)) < 2 or not items):
            item_number = int(bullet.group(2)) if bullet.group(2) else None
            items.append(_Item(line=number, text=bullet.group(3).strip(), number=item_number))
        elif bullet:
            items[-1].children.append((number, bullet.group(3).strip()))
        elif items and (indented or not after_blank):
            # A wrapped line continues the item or the child line above it.
            if items[-1].children:
                child_line, child_text = items[-1].children[-1]
                items[-1].children[-1] = (child_line, f"{child_text} {raw.strip()}")
            else:
                items[-1].text = f"{items[-1].text} {raw.strip()}"
        after_blank = False
    return items


def _split_label(text: str) -> tuple[str, str | None]:
    """Return the text without its trailing ``[source: ...]`` or ``[inferred]`` label, and the label."""
    match = _TRAILING_LABEL.search(text)
    if not match:
        return text.strip(), None
    return text[: match.start()].strip(), match.group(1)


def _check_header(fields: dict[str, _HeaderField], file_stem: str | None, report: _Report) -> str | None:
    """
    Check the header.

    :returns: The type of the spec, if the header has a valid one.
    """
    texts: dict[str, str] = {}
    for key in ("spec", "type", "name", "summary", "source"):
        if key not in fields:
            if key != "source":
                report.error(1, "header-required", f"the header has no '{key}': add a line '{key}: ...'")
            continue
        entry = fields[key]
        if not isinstance(entry.value, str) or not entry.value:
            report.error(entry.line, "header-value", f"'{key}' has to be one line of text")
        elif entry.problem:
            report.error(entry.line, "header-quotes", f"the value of '{key}' {entry.problem}")
        else:
            texts[key] = entry.value

    if "spec" in texts and texts["spec"] != _SPEC_VERSION:
        report.error(fields["spec"].line, "header-spec", f'spec has to be "{_SPEC_VERSION}", found "{texts["spec"]}"')
    if "type" in texts and texts["type"] not in _TYPES:
        choices = ", ".join(_TYPES)
        report.error(fields["type"].line, "header-type", f"type has to be one of {choices}, found '{texts['type']}'")
    if "name" in texts and not _NAME.match(texts["name"]):
        message = f"name has to be lowercase with hyphens, such as 'support-assistant', found '{texts['name']}'"
        report.error(fields["name"].line, "header-name", message)
    elif "name" in texts and file_stem is not None and texts["name"] != file_stem:
        message = f"name is also the file name: rename the file to '{texts['name']}.md' or change the name"
        report.warning(fields["name"].line, "header-file-name", message)
    if "summary" in texts and len(texts["summary"]) > _MAX_SUMMARY_LENGTH:
        message = f"summary has {len(texts['summary'])} characters: shorten it to {_MAX_SUMMARY_LENGTH} or fewer"
        report.error(fields["summary"].line, "header-summary", message)

    tags = fields.get("tags")
    if tags is not None and (not isinstance(tags.value, list) or not all(tags.value)):
        report.error(tags.line, "header-tags", "tags has to be a list of words, such as [support, chat]")
    elif tags is not None and tags.problem:
        report.error(tags.line, "header-quotes", f"a value in 'tags' {tags.problem}")
    return texts["type"] if texts.get("type") in _TYPES else None


def _check_sections(title_line: int | None, sections: list[_Section], report: _Report) -> None:
    if title_line is None:
        report.error(1, "title-missing", "the body has no title: add a line '# <Title>' below the header")
    names = [section.name for section in sections]
    seen: set[str] = set()
    for section in sections:
        if section.name not in _SECTIONS:
            choices = ", ".join(_SECTIONS)
            message = f"'## {section.name}' is not a section of the format: use one of {choices}"
            report.error(section.line, "section-unknown", message)
        elif section.name in seen:
            message = f"'## {section.name}' is there twice: merge the two"
            report.error(section.line, "section-duplicate", message)
        seen.add(section.name)
    for name in _REQUIRED_SECTIONS:
        if name not in names:
            report.error(1, "section-missing", f"the required section '## {name}' is missing")
    known = [name for name in names if name in _SECTIONS]
    known = [name for index, name in enumerate(known) if name not in known[:index]]
    expected = [name for name in _SECTIONS if name in known]
    if known != expected:
        report.error(1, "section-order", "the sections are out of order: write them as " + " > ".join(expected))
    for section in sections:
        if section.name == "Use case" and not any(text.strip() for _, text in section.lines):
            report.error(section.line, "section-empty", "'## Use case' is empty: say what people use this for")
        elif section.name in _OPTIONAL_LISTS and not _items(section.lines):
            report.error(section.line, "section-empty", f"'## {section.name}' is empty: remove it or add entries")
        if section.name != "User scenarios":
            for heading in section.scenarios:
                message = f"only '## User scenarios' has '###' headings: remove '### {heading.name}'"
                report.error(heading.line, "heading-unexpected", message)


def _entries(
    items: list[_Item], letter: str, noun: str, report: _Report, first: int = 1
) -> list[tuple[_Item, str, str]]:
    """
    Check that the items carry the labels ``**X1**``, ``**X2**`` and so on.

    :returns: Each item with a valid label, together with that label, such as ``"R1"``, and its text after the label
        and without the trailing ``[source: ...]`` or ``[inferred]`` label.
    """
    entries = []
    for expected, item in enumerate(items, start=first):
        match = _ENTRY.match(item.text)
        if not match or match.group(1) != letter:
            message = f"{noun} starts with its label: write **{letter}{expected}** in front of the text"
            report.error(item.line, f"{letter}-label", message)
            continue
        if int(match.group(2)) != expected:
            message = (
                f"the labels run {letter}1, {letter}2, ...: expected {letter}{expected}, found {letter}{match.group(2)}"
            )
            report.error(item.line, f"{letter}-label", message)
        entries.append((item, f"{letter}{match.group(2)}", _split_label(match.group(3) or "")[0]))
    return entries


def _check_scenarios(section: _Section, report: _Report) -> None:
    if not section.scenarios:
        message = "'## User scenarios' needs at least one scenario: add a '### <Scenario>' heading with an example"
        report.error(section.line, "scenario-missing", message)
    count = 0
    for scenario in section.scenarios:
        first_text = next((text for _, text in scenario.lines if text.strip()), "")
        if not first_text or _BULLET.match(first_text):
            message = f"the scenario '{scenario.name}' has no description: add one line below the heading"
            report.error(scenario.line, "scenario-description", message)
        examples = _items(scenario.lines)
        if not examples:
            message = f"the scenario '{scenario.name}' has no example: add '- **E{count + 1}**' with Input and Expected"
            report.error(scenario.line, "scenario-example", message)
        for item, _, _ in _entries(examples, "E", "an example", report, first=count + 1):
            labels = []
            for line, text in item.children:
                match = _EXAMPLE_LINE.match(text)
                if not match or not _split_label(match.group(2))[0]:
                    message = "a line below an example reads 'Given: ...', 'Input: ...' or 'Expected: ...'"
                    report.error(line, "example-line", message)
                else:
                    labels.append(match.group(1))
            for needed in ("Input", "Expected"):
                if needed not in labels:
                    report.error(item.line, "example-line", f"the example has no '{needed}:' line: add it below")
        count += len(examples)


def _check_requirements(section: _Section, spec_type: str | None, report: _Report) -> None:
    items = _items(section.lines)
    if not items:
        report.error(section.line, "section-empty", "'## Requirements' is empty: add at least one requirement")
    subject = spec_type or "(?:agent|workflow|index)"
    pattern = re.compile(rf"^(?:the {subject} must\b|(?:when|if)\b.+?,\s*the {subject} must\b)", re.IGNORECASE)
    shown = spec_type or "agent"
    for item, _, text in _entries(items, "R", "a requirement", report):
        if not pattern.match(text):
            message = (
                f"a requirement reads 'The {shown} must ...', 'When ..., the {shown} must ...' or "
                f"'If ..., the {shown} must ...'"
            )
            report.error(item.line, "requirement-form", message)


def _check_inputs_and_outputs(section: _Section, report: _Report) -> None:
    texts = [item.text for item in _items(section.lines)]
    for needed in ("Input", "Output"):
        if not any(text.startswith(f"{needed}:") for text in texts):
            message = f"'## Inputs and outputs' has no '{needed}:' line: add '- {needed}: ...'"
            report.error(section.line, "io-missing", message)


def _check_execution_logic(section: _Section, report: _Report) -> None:
    items = _items(section.lines)
    if not items:
        report.error(section.line, "section-empty", "'## Execution logic' is empty: remove it or add numbered steps")
    for expected, item in enumerate(items, start=1):
        if item.number != expected:
            report.error(
                item.line, "step-number", f"the steps are numbered 1, 2, 3, ...: this one should be {expected}"
            )
        if not _STEP.match(item.text):
            message = "a step reads '**Name**: what happens': put the name in bold and a colon after it"
            report.error(item.line, "step-form", message)


def _check_tools(section: _Section, report: _Report) -> set[str]:
    """
    Check the entries under "Tools, data, and integrations".

    :returns: The labels of the entries, such as ``{"T1", "T2"}``.
    """
    labels = set()
    for item, label, purpose in _entries(_items(section.lines), "T", "an entry", report):
        labels.add(label)
        if not purpose:
            report.error(item.line, "tool-purpose", "an entry starts with one sentence that says what it is for")
        lines: dict[str, str] = {}
        for line, text in item.children:
            match = _TOOL_LINE.match(text)
            value = match.group(2).strip().strip("`") if match else ""
            if not value:
                message = "a line below an entry reads 'Type: ...', 'Name: ...', 'Location: ...' or 'Secret: ...'"
                report.error(line, "tool-line", message)
            elif match:
                lines[match.group(1)] = value
        if lines.get("Type") not in _ENTRY_TYPES:
            choices = ", ".join(_ENTRY_TYPES)
            report.error(item.line, "tool-type", f"the entry needs a 'Type:' line with one of {choices}")
        elif lines["Type"] == "agent" and "Location" not in lines:
            message = "an entry of the type agent needs a 'Location:' line that points to the spec of that agent"
            report.error(item.line, "tool-location", message)
        if "Secret" in lines and not _SECRET_NAME.match(lines["Secret"]):
            message = (
                "'Secret:' holds the name of the variable with the secret, such as DOCS_MCP_TOKEN, never the secret"
            )
            report.error(item.line, "tool-secret", message)
    return labels


def _check_decisions(section: _Section, report: _Report) -> set[str]:
    """
    Check the entries under "Technical decisions".

    :returns: The labels of the entries, such as ``{"D1", "D2"}``.
    """
    labels = set()
    for item, label, text in _entries(_items(section.lines), "D", "a decision", report):
        labels.add(label)
        if not _DECISION.match(text):
            message = "a decision reads '**D1** Name: decision', for example '**D1** Chat model: GPT-5.4 mini.'"
            report.error(item.line, "decision-form", message)
    return labels


def _check_questions(section: _Section, report: _Report) -> None:
    for item, _, text in _entries(_items(section.lines), "Q", "a question", report):
        if not _DEFAULT.search(text):
            message = "an open question needs a suggested answer: add 'Default: ...' after the question"
            report.error(item.line, "question-default", message)


def _check_references(sections: list[_Section], tools: set[str], decisions: set[str], report: _Report) -> None:
    """Check that every ``(T1)`` and ``(D1)`` in the text points to an entry that exists."""
    homes = {"T": "Tools, data, and integrations", "D": "Technical decisions"}
    known = {"T": tools, "D": decisions}
    for section in sections:
        for line, text in section.all_lines():
            mentioned = [
                reference
                for group in _PARENTHESES.findall(_ANY_LABEL.sub("", text))
                for reference in _REFERENCE.findall(group)
            ]
            for reference in mentioned:
                home = homes[reference[0]]
                if section.name != home and reference not in known[reference[0]]:
                    message = f"{reference} is mentioned, but '## {home}' has no entry {reference}"
                    report.error(line, "reference-missing", message)


def _check_labels(sections: dict[str, _Section], root: Path, report: _Report) -> None:
    """Check that every example, requirement, tool entry and decision ends with a label, and that its sources exist."""
    labelled: list[tuple[int, str, str]] = []
    for name in ("Requirements", "Tools, data, and integrations", "Technical decisions"):
        if name in sections:
            for item in _items(sections[name].lines):
                match = _ENTRY.match(item.text)
                if match:
                    labelled.append((item.line, f"{match.group(1)}{match.group(2)}", item.text))
    if "User scenarios" in sections:
        for scenario in sections["User scenarios"].scenarios:
            for item in _items(scenario.lines):
                match = _ENTRY.match(item.text)
                for line, text in item.children:
                    if match and text.startswith("Expected:"):
                        labelled.append((line, f"the 'Expected:' line of {match.group(1)}{match.group(2)}", text))

    line_counts: dict[str, int | None] = {}
    for line, what, text in labelled:
        label = _split_label(text)[1]
        if label is None:
            message = (
                f"{what} has no label: end it with [source: path:line], or with [inferred] if the code doesn't say it"
            )
            report.error(line, "label-missing", message)
        elif label != "inferred":
            for source in label[len("source:") :].split(","):
                _check_source(source.strip(), line=line, root=root, line_counts=line_counts, report=report)


def _check_source(source: str, *, line: int, root: Path, line_counts: dict[str, int | None], report: _Report) -> None:
    match = _SOURCE.match(source)
    if not match:
        message = f"can't read the source '{source}': write path:line or path:first-last, several with commas between"
        report.error(line, "label-form", message)
        return
    path, first, last = match.group("path").strip(), int(match.group("first")), int(match.group("last") or 0)
    # `Path("/app/agent.py").is_absolute()` is False on Windows, so the check doesn't rely on the current system.
    as_windows = PureWindowsPath(path)
    if path.startswith(("/", "\\")) or as_windows.is_absolute() or ".." in as_windows.parts:
        report.error(line, "label-form", f"the source '{path}' has to be a path below the root of the repository")
        return
    if path not in line_counts:
        file = root / path
        line_counts[path] = len(file.read_bytes().splitlines()) if file.is_file() else None
    count = line_counts[path]
    if count is None:
        message = f"the source '{path}' doesn't exist below '{root}': fix the path, or pass the repository with --root"
        report.error(line, "source-missing", message)
    elif first < 1 or max(first, last) > count or (last and last < first):
        message = f"the source '{source}' points outside the file: '{path}' has {count} lines"
        report.error(line, "source-line", message)


def check_text(
    text: str, *, path: str = "<text>", from_code: bool = False, final: bool = False, root: Path | None = None
) -> list[Finding]:
    """
    Check the text of one spec file.

    :param text: The content of the spec file.
    :param path: The path that the findings name. If it ends with ``.md``, the file name is compared with the
        ``name`` in the header.
    :param from_code: Whether the spec was written from existing code. If so, every example, requirement, tool entry
        and decision has to end with a ``[source: path:line]`` or ``[inferred]`` label.
    :param final: Whether the spec is about to be built from. If so, it must not have open questions.
    :param root: The folder that the paths in ``[source: ...]`` labels start from. Defaults to the current folder.
    :returns: The findings, ordered by line.
    """
    report = _Report(path=path)
    lines = text.splitlines()
    spec_type, body_start = None, 0
    if lines and lines[0].strip() == "---":
        header = _parse_header(lines, report)
        if header is None:
            return report.findings
        fields, body_start = header
        spec_type = _check_header(fields, Path(path).stem if path.endswith(".md") else None, report)
    else:
        report.error(1, "header-missing", "the file must start with a header between two '---' lines")

    title_line, sections = _parse_body(lines, body_start)
    _check_sections(title_line, sections, report)
    by_name: dict[str, _Section] = {}
    for section in sections:
        by_name.setdefault(section.name, section)

    if "User scenarios" in by_name:
        _check_scenarios(by_name["User scenarios"], report)
    if "Requirements" in by_name:
        _check_requirements(by_name["Requirements"], spec_type, report)
    if "Inputs and outputs" in by_name:
        _check_inputs_and_outputs(by_name["Inputs and outputs"], report)
    if "Execution logic" in by_name:
        _check_execution_logic(by_name["Execution logic"], report)
    tools = (
        _check_tools(by_name["Tools, data, and integrations"], report)
        if "Tools, data, and integrations" in by_name
        else set()
    )
    decisions = _check_decisions(by_name["Technical decisions"], report) if "Technical decisions" in by_name else set()
    if "Open questions" in by_name:
        _check_questions(by_name["Open questions"], report)
        if final:
            message = (
                "the spec still has open questions: get the answers, write them into the spec and delete this "
                "section before anything is built"
            )
            report.error(by_name["Open questions"].line, "open-questions", message)
    _check_references(sections, tools, decisions, report)
    if from_code:
        _check_labels(by_name, root or Path.cwd(), report)
    return sorted(report.findings, key=lambda finding: finding.line)


def check_file(path: Path, *, from_code: bool = False, final: bool = False, root: Path | None = None) -> list[Finding]:
    """
    Check one spec file.

    :param path: The spec file.
    :param from_code: Whether the spec was written from existing code, see `check_text`.
    :param final: Whether the spec is about to be built from, see `check_text`.
    :param root: The folder that the paths in ``[source: ...]`` labels start from. Defaults to the current folder.
    :returns: The findings, ordered by line.
    """
    if not path.is_file():
        return [Finding(path=str(path), line=1, level="error", code="file-missing", message="the file doesn't exist")]
    return check_text(path.read_text(encoding="utf-8"), path=str(path), from_code=from_code, final=final, root=root)


def main(argv: list[str] | None = None) -> int:
    """
    Run the checker from the command line.

    :param argv: The arguments. Defaults to the arguments of the process.
    :returns: 1 if at least one error was found, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Check spec files against the spec format 0.1.")
    parser.add_argument("specs", nargs="+", type=Path, metavar="SPEC.md", help="a spec file")
    parser.add_argument(
        "--from-code",
        action="store_true",
        help="the spec was written from existing code: require a [source: path:line] or [inferred] label on every "
        "example, requirement, tool entry and decision",
    )
    parser.add_argument(
        "--root", type=Path, metavar="DIR", help="the folder that the paths in [source: ...] labels start from"
    )
    parser.add_argument(
        "--final", action="store_true", help="the spec is about to be built from: allow no open questions"
    )
    parser.add_argument("--json", action="store_true", help="print the findings as JSON")
    arguments = parser.parse_args(argv)

    findings = [
        finding
        for spec in arguments.specs
        for finding in check_file(spec, from_code=arguments.from_code, final=arguments.final, root=arguments.root)
    ]
    errors = sum(finding.level == "error" for finding in findings)
    if arguments.json:
        print(json.dumps([asdict(finding) for finding in findings], indent=2))
    else:
        for finding in findings:
            print(finding)
        print(f"{len(arguments.specs)} spec(s) checked: {errors} error(s), {len(findings) - errors} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
