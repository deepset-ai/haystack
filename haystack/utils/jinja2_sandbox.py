# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import Callable
from types import ModuleType
from typing import Any, TypeVar

from jinja2.sandbox import SandboxedEnvironment

# Roots of modules whose callables must never be invocable from a template. Reaching one of these
# from inside a rendered template is only possible after a sandbox escape (e.g. a custom filter that
# returns a module object), so blocking the call is a defense-in-depth backstop. `builtins` is
# deliberately excluded: ordinary template operations such as `{{ name.upper() }}` resolve to
# builtin methods, and blocking those would break legitimate templates.
_UNSAFE_MODULE_ROOTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "importlib",
        "ctypes",
        "posix",
        "nt",
        "pty",
        "pickle",
        "shelve",
        "marshal",
        "multiprocessing",
        "code",
        "pdb",
    }
)

# Roots of Haystack's own packages. Callables defined under these roots are denied by default in
# templates: templates are meant to interpolate values, not construct objects or perform I/O, and
# several Haystack methods read files, fetch URLs, execute tool functions, or resolve secrets
# (`ByteStream.from_file_path`, `FileContent.from_url`, `Tool.invoke`, `Secret.resolve_value`, ...).
# The few callables that back Haystack's template extensions opt out via :func:`template_callable`.
_HAYSTACK_MODULE_ROOTS: frozenset[str] = frozenset({"haystack", "haystack_experimental", "haystack_integrations"})

F = TypeVar("F", bound=Callable[..., Any])


def template_callable(func: F) -> F:
    """
    Mark a Haystack-defined callable as callable from sandboxed Jinja templates.

    `HaystackSandboxedEnvironment` refuses to call Haystack-defined callables by default. The only
    legitimate exceptions are the methods backing Haystack's own template extensions (`{% message %}`,
    `{% insert %}`, `{% now %}`), which Jinja compiles into calls that pass through the sandbox's
    callable check. Apply this decorator only to callables that take full control of their inputs
    and perform no I/O.

    When decorating a classmethod or staticmethod, place this decorator *below*
    ``@classmethod``/``@staticmethod`` so it marks the raw function, to which bound methods proxy
    attribute reads.
    """
    func.template_callable = True  # type: ignore[attr-defined]  # dynamic marker attribute read by the sandbox
    return func


class HaystackSandboxedEnvironment(SandboxedEnvironment):
    """
    A `SandboxedEnvironment` hardened against sandbox-escape gadgets.

    On top of Jinja2's stock sandbox it additionally:

    - refuses attribute access on module objects, so a module that leaks into the template context
      (e.g. via a custom filter that imports one) cannot be walked into (`os.system`, ...);
    - refuses access to `Tool.function`/`Tool.async_function`, which hold an application-defined
      callable the module-root checks below cannot recognize;
    - refuses to call module objects, and refuses to call any callable whose defining module is
      rooted in a dangerous standard-library module (see :data:`_UNSAFE_MODULE_ROOTS`);
    - refuses to call any callable defined by Haystack (see :data:`_HAYSTACK_MODULE_ROOTS`) unless
      it is explicitly marked with :func:`template_callable`. Templates interpolate values; they have
      no business calling factories or methods that read files, fetch URLs, execute tools, or
      resolve secrets.

    Haystack's own template extensions (`{% message %}`, `{% insert %}`, `{% now %}`) are backed by
    `template_callable`-marked methods and keep working. Note that Jinja invokes *filters* directly,
    bypassing `is_safe_callable`, so this does not constrain what a registered `custom_filters`
    function itself does; it only governs attribute access and calls written in template text.
    """

    def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
        """Reject access to module attributes and `Tool` callables; otherwise defer to the stock sandbox."""
        # Templates never legitimately reach into a module object's attributes.
        if isinstance(obj, ModuleType):
            return False
        if attr in ("function", "async_function"):
            # Imported lazily: a top-level import of haystack.tools here would be circular, since
            # modules imported by haystack.tools import this module.
            from haystack.tools.tool import Tool

            if isinstance(obj, Tool):
                return False
        return super().is_safe_attribute(obj, attr, value)

    def is_safe_callable(self, obj: Any) -> bool:
        """Reject modules, dangerous-module callables, and unmarked Haystack callables; else defer to super."""
        if isinstance(obj, ModuleType):
            return False
        root = (getattr(obj, "__module__", "") or "").split(".", 1)[0]
        if root in _UNSAFE_MODULE_ROOTS:
            return False
        owner_root = ""
        if inspect.ismethod(obj):
            # `root` comes from the defining module, which covers user subclasses inheriting a
            # Haystack method; the owner's module covers Haystack classes inheriting an external one.
            owner = obj.__self__ if isinstance(obj.__self__, type) else type(obj.__self__)
            owner_root = (getattr(owner, "__module__", "") or "").split(".", 1)[0]
        if (root in _HAYSTACK_MODULE_ROOTS or owner_root in _HAYSTACK_MODULE_ROOTS) and not getattr(
            obj, "template_callable", False
        ):
            return False
        return super().is_safe_callable(obj)
