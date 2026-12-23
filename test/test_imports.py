# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from haystack.lazy_imports import LazyImport


def test_lazy_importer_avoids_importing_unused_modules():
    # Save the original state of the module if it exists
    original_imported = sys.modules.get("haystack.components.generators.chat.azure")

    with patch.dict(sys.modules):
        # Remove the module from sys.modules if it was already imported
        if original_imported:
            del sys.modules["haystack.components.generators.chat.azure"]

        from haystack.components.generators.chat import OpenAIChatGenerator  # Import the intended class # noqa: F401

        assert "haystack.components.generators.chat.openai" in sys.modules.keys()
        assert "haystack.components.generators.chat.azure" not in sys.modules.keys()

    # Restore the module if it was previously imported (preserves test isolation)
    if original_imported:
        sys.modules["haystack.components.generators.chat.azure"] = original_imported


def test_import_error_is_suppressed_and_deferred():
    with LazyImport() as lazy_import:
        import a_module  # noqa: F401

    assert lazy_import._deferred is not None
    exc_value, message = lazy_import._deferred
    assert isinstance(exc_value, ImportError)
    expected_message = (
        "Haystack failed to import the optional dependency 'a_module'. Try 'pip install a_module'. "
        "Original error: No module named 'a_module'"
    )
    assert expected_message in message


def test_os_error_during_import_is_suppressed_and_deferred(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    broken_mod = tmp_path / "fake_broken_torch.py"
    broken_mod.write_text('raise OSError("[WinError 126] simulated DLL load failure")\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "fake_broken_torch", raising=False)

    with LazyImport() as lazy_import:
        import fake_broken_torch  # type: ignore[import-not-found]  # noqa: F401

    assert not lazy_import.is_successful()
    assert lazy_import._deferred is not None
    exc_value, message = lazy_import._deferred
    assert isinstance(exc_value, OSError)
    assert "Haystack failed to import the optional dependency 'fake_broken_torch'." in message
    assert "Try 'pip install fake_broken_torch'." in message
    assert "[WinError 126] simulated DLL load failure" in message

    with pytest.raises(ImportError, match="fake_broken_torch") as exc_info:
        lazy_import.check()
    assert exc_info.value.__cause__ is exc_value


def test_os_error_without_child_frame_uses_fallback_message():
    with LazyImport(message="Run 'pip install \"transformers[torch]\"'") as lazy_import:
        raise OSError("shared library missing")

    assert not lazy_import.is_successful()
    with pytest.raises(ImportError, match="shared library missing") as exc_info:
        lazy_import.check()
    assert "Run 'pip install \"transformers[torch]\"'" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)


def test_unrelated_error_is_not_suppressed():
    with pytest.raises(RuntimeError, match="unrelated"):
        with LazyImport():
            raise RuntimeError("unrelated")
