# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from types import TracebackType

from lazy_imports.try_import import _DeferredImportExceptionContextManager

DEFAULT_IMPORT_ERROR_MSG = "Try 'pip install {}'"


def _extract_failed_module_name(traceback: TracebackType | None) -> str | None:
    """Return the top-level module name from the first non-importlib frame below the ``with`` block."""
    tb = traceback.tb_next if traceback is not None else None
    while tb is not None:
        mod_name = tb.tb_frame.f_globals.get("__name__")
        if isinstance(mod_name, str) and mod_name and not mod_name.startswith("importlib"):
            return mod_name.split(".")[0]
        tb = tb.tb_next
    return None


class LazyImport(_DeferredImportExceptionContextManager):
    """
    A context manager that provides controlled handling of import errors.

    It adds the possibility to customize the error messages.

    NOTE: Despite its name, this class does not delay the actual import operation.
    For installed modules: executes the import immediately.
    For uninstalled or broken modules (e.g. missing shared libraries raising ``OSError``):
    captures the error and defers it until check() is called.
    """

    def __init__(self, message: str = DEFAULT_IMPORT_ERROR_MSG) -> None:
        super().__init__()
        self.import_error_msg = message

    def __exit__(
        self, exc_type: type[Exception] | None, exc_value: Exception | None, traceback: TracebackType | None
    ) -> bool | None:
        """
        Exit the context manager.

        Args:
            exc_type:
                Raised exception type. :obj:`None` if nothing is raised.
            exc_value:
                Raised exception object. :obj:`None` if nothing is raised.
            traceback:
                Associated traceback. :obj:`None` if nothing is raised.

        Returns:
            :obj:`None` if nothing is deferred, otherwise :obj:`True`.
            :obj:`True` will suppress any exceptions avoiding them from propagating.

        """
        if isinstance(exc_value, ImportError):
            message = (
                f"Haystack failed to import the optional dependency '{exc_value.name}'. "
                f"{self.import_error_msg.format(exc_value.name)}. Original error: {exc_value}"
            )
            self._deferred = (exc_value, message)
            return True
        if isinstance(exc_value, OSError):
            dep_name = _extract_failed_module_name(traceback)
            if dep_name:
                message = (
                    f"Haystack failed to import the optional dependency '{dep_name}'. "
                    f"{self.import_error_msg.format(dep_name)}. Original error: {exc_value}"
                )
            else:
                message = (
                    "Haystack failed to import an optional dependency. "
                    f"{self.import_error_msg.format('the required package')}. Original error: {exc_value}"
                )
            self._deferred = (exc_value, message)
            return True
        return None
