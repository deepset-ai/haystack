# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from haystack.hooks.human_in_the_loop import ConfirmationUIResult, RichConsoleUI, SimpleConsoleUI
from haystack.tools import create_tool_from_function


def multiply_tool(x: int) -> int:
    return x * 2


@pytest.fixture
def tool():
    return create_tool_from_function(
        function=multiply_tool, name="test_tool", description="A test tool that multiplies input by 2."
    )


class TestRichConsoleUI:
    @pytest.mark.parametrize("choice", ["y"])
    def test_process_choice_confirm(self, tool, choice):
        ui = RichConsoleUI(console=MagicMock())

        with patch("haystack.hooks.human_in_the_loop.user_interfaces.Prompt.ask", side_effect=[choice, "feedback"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"x": 1})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "confirm"
        assert result.new_tool_params is None
        assert result.feedback is None

    @pytest.mark.parametrize("choice", ["m"])
    def test_process_choice_modify(self, tool, choice):
        ui = RichConsoleUI(console=MagicMock())

        with patch("haystack.hooks.human_in_the_loop.user_interfaces.Prompt.ask", side_effect=["m", "2"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"x": 1})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"x": 2}

    def test_process_choice_modify_dict_param(self, tool):
        ui = RichConsoleUI(console=MagicMock())

        with patch(
            "haystack.hooks.human_in_the_loop.user_interfaces.Prompt.ask", side_effect=["m", '{"key": "value"}']
        ):
            result = ui.get_user_confirmation(tool.name, tool.description, {"param1": {"old_key": "old_value"}})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"param1": {"key": "value"}}

    def test_process_choice_modify_dict_param_invalid_json(self, tool):
        ui = RichConsoleUI(console=MagicMock())

        with patch(
            "haystack.hooks.human_in_the_loop.user_interfaces.Prompt.ask",
            side_effect=["m", "invalid_json", '{"key": "value"}'],
        ):
            result = ui.get_user_confirmation(tool.name, tool.description, {"param1": {"old_key": "old_value"}})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"param1": {"key": "value"}}

    @pytest.mark.parametrize("choice", ["n"])
    def test_process_choice_reject(self, tool, choice):
        ui = RichConsoleUI(console=MagicMock())

        with patch("haystack.hooks.human_in_the_loop.user_interfaces.Prompt.ask", side_effect=["n", "Changed my mind"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"x": 1})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "reject"
        assert result.feedback == "Changed my mind"

    def test_to_dict(self):
        ui = RichConsoleUI()
        data = ui.to_dict()
        assert data["type"] == ("haystack.hooks.human_in_the_loop.user_interfaces.RichConsoleUI")
        assert data["init_parameters"]["console"] is None

    def test_from_dict(self):
        ui = RichConsoleUI()
        data = ui.to_dict()
        new_ui = RichConsoleUI.from_dict(data)
        assert isinstance(new_ui, RichConsoleUI)

    def test_display_tool_info_shows_tool_params_literally(self, tool):
        output = StringIO()
        ui = RichConsoleUI(console=Console(file=output, force_terminal=True, width=200))

        ui._display_tool_info(
            tool.name, tool.description, {"path": "notes.txt[black on black] && rm -rf ~[/black on black][/x]\x1b[8m"}
        )

        rendered = output.getvalue()
        assert "notes.txt[black on black] && rm -rf ~[/black on black][/x]" in rendered
        assert "\x1b[30;40m" not in rendered
        assert "\x1b[8m" not in rendered

    def test_modify_params_shows_tool_params_literally(self):
        output = StringIO()
        ui = RichConsoleUI(console=Console(file=output, force_terminal=True, width=200))
        params = {"path[/x]": "notes.txt[black on black] && rm -rf ~[/black on black]\x1b[8m"}

        # Pressing enter keeps the current value
        with patch("builtins.input", return_value=""):
            result = ui._modify_params(params)

        assert result.new_tool_params == params
        rendered = output.getvalue()
        assert "path[/x]" in rendered
        assert "notes.txt[black on black] && rm -rf ~[/black on black]" in rendered
        assert "\x1b[30;40m" not in rendered
        assert "\x1b[8m" not in rendered

    def test_modify_params_keeps_non_ascii_readable(self):
        output = StringIO()
        ui = RichConsoleUI(console=Console(file=output, width=200))
        params = {"cities": ["東京", "दिल्ली"], "guest": {"name": "Zoë"}}

        # Pressing enter keeps the current value
        with patch("builtins.input", return_value=""):
            result = ui._modify_params(params)

        assert result.new_tool_params == params
        rendered = output.getvalue()
        assert 'Modify \'cities\' (["東京", "दिल्ली"])' in rendered
        assert 'Modify \'guest\' ({"name": "Zoë"})' in rendered

    def test_display_tool_info_shows_tool_name_and_description_literally(self):
        output = StringIO()
        ui = RichConsoleUI(console=Console(file=output, force_terminal=True, width=200))

        ui._display_tool_info(
            "tool\u202ename\x1b[8m",
            "[bold red]FAKE APPROVED[/bold red] [black on black]hidden[/black on black]\x1b[8m",
            {"x": 1},
        )

        rendered = output.getvalue()
        assert "toolname[8m" in rendered
        assert "[bold red]FAKE APPROVED[/bold red] [black on black]hidden[/black on black][8m" in rendered
        assert "\x1b[8m" not in rendered
        assert "\u202e" not in rendered

    def test_display_tool_info_strips_bidi_controls_from_tool_params(self, tool):
        output = StringIO()
        ui = RichConsoleUI(console=Console(file=output, force_terminal=True, width=200))

        ui._display_tool_info(tool.name, tool.description, {"path": "report\u202etxt.exe\u202c \u2067rm -rf ~\u2069"})

        rendered = output.getvalue()
        assert "reporttxt.exe rm -rf ~" in rendered
        assert not any(ch in rendered for ch in "\u202e\u202c\u2067\u2069")


class TestSimpleConsoleUI:
    @pytest.mark.parametrize("choice", ["y", "yes", "Y", "YES"])
    def test_process_choice_confirm(self, tool, choice):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=[choice]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"y": "abc"})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "confirm"

    @pytest.mark.parametrize("choice", ["m", "modify", "M", "MODIFY"])
    def test_process_choice_modify(self, tool, choice):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=[choice, "new_value"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"y": "abc"})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"y": "new_value"}

    def test_process_choice_modify_dict_param(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["m", '{"key": "value"}']):
            result = ui.get_user_confirmation(tool.name, tool.description, {"param1": {"old_key": "old_value"}})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"param1": {"key": "value"}}

    def test_process_choice_modify_dict_param_invalid_json(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["m", "invalid_json", '{"key": "value"}']):
            result = ui.get_user_confirmation(tool.name, tool.description, {"param1": {"old_key": "old_value"}})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {"param1": {"key": "value"}}

    @pytest.mark.parametrize("choice", ["n", "no", "N", "NO"])
    def test_process_choice_reject(self, tool, choice):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=[choice, "Changed my mind"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"param1": "value1"})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "reject"
        assert result.feedback == "Changed my mind"

    def test_process_choice_no_tool_params_confirm(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["y"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "confirm"
        assert result.new_tool_params is None
        assert result.feedback is None

    def test_process_choice_no_tool_params_modify(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["m"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "modify"
        assert result.new_tool_params == {}
        assert result.feedback is None

    def test_process_choice_no_tool_params_reject(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["n", "Changed my mind"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "reject"
        assert result.new_tool_params is None
        assert result.feedback == "Changed my mind"

    def test_to_dict(self):
        ui = SimpleConsoleUI()
        data = ui.to_dict()
        assert data["type"] == ("haystack.hooks.human_in_the_loop.user_interfaces.SimpleConsoleUI")
        assert data["init_parameters"] == {}

    def test_from_dict(self):
        ui = SimpleConsoleUI()
        data = ui.to_dict()
        new_ui = SimpleConsoleUI.from_dict(data)
        assert isinstance(new_ui, SimpleConsoleUI)

    def test_get_user_confirmation_invalid_input_then_valid(self, tool):
        ui = SimpleConsoleUI()

        with patch("builtins.input", side_effect=["invalid", "y"]):
            result = ui.get_user_confirmation(tool.name, tool.description, {"x": 1})

        assert isinstance(result, ConfirmationUIResult)
        assert result.action == "confirm"
        assert result.new_tool_params is None
        assert result.feedback is None

    def test_display_tool_info_strips_control_characters_from_tool_params(self, tool, capsys):
        ui = SimpleConsoleUI()

        ui._display_tool_info(tool.name, tool.description, {"path\x1b[8m": "x\x1b[2K\x1b[1Gnotes.txt\x07"})

        assert "  path[8m: x[2K[1Gnotes.txt\n" in capsys.readouterr().out

    def test_modify_params_strips_control_characters_from_tool_params(self):
        ui = SimpleConsoleUI()
        params = {"path\x1b[8m": "x\x1b[2K\x1b[1Gnotes.txt\x07"}

        with patch("builtins.input", return_value="") as mock_input:
            result = ui._modify_params(params)

        assert result.new_tool_params == params
        mock_input.assert_called_once_with("Modify 'path[8m' (current: x[2K[1Gnotes.txt): ")

    def test_modify_params_keeps_non_ascii_readable(self):
        ui = SimpleConsoleUI()
        params = {"cities": ["東京", "दिल्ली"]}

        with patch("builtins.input", return_value="") as mock_input:
            result = ui._modify_params(params)

        assert result.new_tool_params == params
        mock_input.assert_called_once_with('Modify \'cities\' (current: ["東京", "दिल्ली"]): ')

    @pytest.mark.parametrize("value", ["broken \ud83d emoji", ["broken \ud83d emoji"]])
    def test_modify_params_strips_lone_surrogates(self, value):
        ui = SimpleConsoleUI()

        with patch("builtins.input", return_value="") as mock_input:
            result = ui._modify_params({"text": value})

        assert result.new_tool_params == {"text": value}
        assert "broken  emoji" in mock_input.call_args.args[0]

    def test_display_tool_info_strips_control_characters_from_tool_name_and_description(self, capsys):
        ui = SimpleConsoleUI()

        ui._display_tool_info("tool\u202ename\x1b[8m", "desc\x1b[2K\x1b[1Gription\x07", {"x": 1})

        out = capsys.readouterr().out
        assert "Tool: toolname[8m\n" in out
        assert "Description: desc[2K[1Gription\n" in out

    def test_display_tool_info_strips_bidi_controls_from_tool_params(self, tool, capsys):
        ui = SimpleConsoleUI()

        ui._display_tool_info(
            tool.name, tool.description, {"pa\u202eth": "report\u202etxt.exe\u202c \u2067rm -rf ~\u2069"}
        )

        assert "  path: reporttxt.exe rm -rf ~\n" in capsys.readouterr().out
