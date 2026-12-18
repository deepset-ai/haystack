# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Security primitives for pipeline deserialization.

This module provides an allowlist mechanism that gates arbitrary imports.

Three ways to extend the allowlist:
- Per-call kwarg: `Pipeline.load(..., allowed_modules=["mypkg.*"])`
- Process-wide programmatic API: :func:`allow_deserialization_module`
- Environment variable: `HAYSTACK_DESERIALIZATION_ALLOWLIST="mypkg.*,otherpkg.*"`

Callables are held to a stricter rule than classes. From the packages on the default allowlist, serialized
data can only name the few callables Haystack serializes itself (see `_DESERIALIZABLE_CALLABLES`) and the
functions behind `@tool` / `@hook` objects. Allowlisting a module in one of the three ways above vouches for
every callable in it.

The two-mode loading API (`unsafe=True`) bypasses the allowlist entirely. For deployments that only
ever load fully trusted pipelines and cannot pass `unsafe=True` at every call site, the process-wide
environment variable `HAYSTACK_UNSAFE_DESERIALIZATION=1` is equivalent to `unsafe=True` on every load:
it disables *all* deserialization safety checks (the module allowlist, the builtin/import-primitive
and control-plane denylists, the object-internals traversal guard, and the refusal to honor a
component's own `unsafe: true` flag). Only enable it when every pipeline loaded by the process is
trusted. Its value is read once, on the first deserialization in the process, and then frozen for the
process lifetime, so nothing that runs later can turn the safety checks off (or back on).
"""

import builtins
import contextvars
import fnmatch
import importlib
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType
from typing import TypeVar

from haystack import logging
from haystack.core.errors import DeserializationError

# The default allowlist covers Haystack's own packages plus a small set of standard-library type modules
# that are commonly referenced in serialized type annotations (e.g. `typing.List[str]`,
# `collections.deque`). Importing these modules has no meaningful side effects on its own.
DEFAULT_ALLOWED_MODULES: tuple[str, ...] = (
    "haystack",
    "haystack_integrations",
    "haystack_experimental",
    "builtins",
    "typing",
    "collections",
)
DESERIALIZATION_ALLOWLIST_ENV_VAR = "HAYSTACK_DESERIALIZATION_ALLOWLIST"

# Process-wide "off switch": when set to a truthy value, deserialization behaves as if every load
# were called with `unsafe=True` (see `_is_unsafe_deserialization`). Unlike the allowlist env var,
# this disables *all* safety checks, so it must only be used when every pipeline the process loads
# is trusted.
UNSAFE_DESERIALIZATION_ENV_VAR = "HAYSTACK_UNSAFE_DESERIALIZATION"

# `builtins` is on the default allowlist because deserialization legitimately needs builtin *types*
# (e.g. `builtins.str`, used in serialized type annotations and as nested `{"type": ...}` class
# references) and the few builtin callables listed in `_DESERIALIZABLE_CALLABLES` (e.g.
# `serialize_callable(print)` -> `"builtins.print"`). The module-granular allowlist is too coarse
# to separate those from dangerous members, so the two builtin-resolving contexts are gated
# differently:
#   - Type / class contexts (`deserialize_type`, `import_class_by_name`) require the resolved
#     builtin to be a `type` (see :func:`_check_builtin_is_type`). That lets every builtin type
#     through while rejecting every builtin *function*, with no denylist to maintain.
#   - The callable context (`deserialize_callable`) resolves only the listed builtins (see
#     :func:`_check_callable_deserializable`). It also rejects the dangerous builtin *callables* named
#     below (see :func:`_check_not_denied_builtin`), which still decides the outcome when an application
#     allowlists a module that aliases one of them (`io.open is builtins.open`).
_DENIED_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "eval",  # arbitrary code execution
        "exec",  # arbitrary code execution
        "compile",  # arbitrary code compilation
        "__import__",  # dynamic import of any module (gateway to os/subprocess/...)
        "open",  # filesystem read/write
        "getattr",  # attribute-traversal gadget (classic sandbox escape)
        "setattr",  # arbitrary attribute mutation
        "delattr",  # arbitrary attribute deletion
        "globals",  # access to module namespaces
        "locals",  # access to local namespaces
        "vars",  # access to object/module namespaces
        "breakpoint",  # runs the PYTHONBREAKPOINT hook
        "__build_class__",  # dynamic class creation
        "type",  # dynamic class creation via type(name, bases, dict)
    }
)

# Resolve names to objects once so callers can match by identity, which also catches aliases that
# reach the same builtin via a different import path (e.g. `io.open is builtins.open`).
_DENIED_BUILTIN_OBJECTS: frozenset = frozenset([getattr(builtins, name) for name in _DENIED_BUILTIN_NAMES])

# Import primitives are functional twins of the denied builtin `__import__`: they load an arbitrary
# module by name (the gateway to `os`/`subprocess`/...). The module-granular allowlist does not stop
# them, because a wrapper like `haystack.utils.type_serialization.thread_safe_import` lives inside
# the allowlisted `haystack` namespace and reports `__module__ == "haystack..."`, and the builtin
# denylist above only matches `builtins` members by identity. Deny these import primitives too.
_DENIED_CALLABLE_OBJECTS: frozenset = frozenset({importlib.import_module, importlib.reload})
# `thread_safe_import` is matched by its (`__module__`, `__qualname__`) pair rather than by identity
# so this module need not import `haystack.utils.type_serialization` (which itself imports from this
# module, so an import here would be circular).
_DENIED_CALLABLE_QUALNAMES: frozenset[tuple[str, str]] = frozenset(
    {("haystack.utils.type_serialization", "thread_safe_import")}
)

# The default allowlist admits whole packages so their components and types can be deserialized. For
# callables that is too coarse, and a denylist cannot make up for it. A serialized `Agent` calls whatever
# callable it is given (`Tool.function`, `State` handlers, hook functions) with arguments the same data
# chooses, and passes one call's result to the next, so every function and class in those packages would
# have to be audited as something untrusted data can invoke, again with each release: `typing._eval_type`
# evaluates a string, and a class used as a function builds an object from chosen arguments. So from the
# default-allowlisted packages only the callables listed here resolve, as (`__module__`, `__qualname__`)
# pairs. These are the callables Haystack serializes itself: the defaults of its components and tools, and
# the ones its examples pass. The list is closed on purpose. An application that wants serialized data to
# name another callable defines it in a module of its own and allowlists that module.
_DESERIALIZABLE_CALLABLES: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "print"),
        ("builtins", "str"),
        ("haystack.components.agents.state.state_utils", "merge_lists"),
        ("haystack.components.agents.state.state_utils", "replace_values"),
        ("haystack.components.generators.utils", "print_streaming_chunk"),
        ("haystack.tools.agent_tool", "agent_result_to_string"),
        ("haystack.utils.azure", "default_azure_ad_token_provider"),
        # Helpers for testing callable serialization.
        ("haystack.testing.callable_serialization.random_callable", "callable_to_deserialize"),
        ("haystack.testing.sample_components.accumulate", "_default_function"),
    }
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _DeserializationContext:
    extra_allowed: tuple[str, ...] = field(default_factory=tuple)
    unsafe: bool = False


_current_context: contextvars.ContextVar[_DeserializationContext | None] = contextvars.ContextVar(
    "haystack_deserialization_context", default=None
)


def _get_context() -> _DeserializationContext:
    ctx = _current_context.get()
    return ctx if ctx is not None else _DeserializationContext()


# Snapshot of `UNSAFE_DESERIALIZATION_ENV_VAR`, read once and then frozen for the process lifetime
# (`None` means "not read yet"). Freezing it is a security property, not an optimization: the first
# read happens before any deserialized data can run, so a hostile pipeline cannot turn the safety
# checks off *while it is being loaded*. Without it, any route from serialized data to `os.environ`
# is a full bypass — e.g. an allowlisted module that binds `os.environ` at module scope, whose
# `update` resolves because it is `collections.abc.MutableMapping.update` and `collections` is on
# the default allowlist. The read is deliberately lazy rather than done at import time, so that a
# `load_dotenv()` (or any other env setup) that runs before the first load is still honored.
_unsafe_env_snapshot: bool | None = None


def _unsafe_env_enabled() -> bool:
    """
    Return whether the process-wide unsafe-deserialization env var was set to a truthy value.

    :data:`UNSAFE_DESERIALIZATION_ENV_VAR` is read on the first deserialization check in the process
    and the result is then frozen for the process lifetime (see `_unsafe_env_snapshot`): later writes
    to the variable are ignored, in either direction. A warning is logged when the snapshot is taken
    and found active, since it turns off all deserialization safety for the whole process.
    """
    global _unsafe_env_snapshot
    snapshot = _unsafe_env_snapshot
    if snapshot is None:
        # A benign race: concurrent first readers compute the same value from the same environment.
        snapshot = os.environ.get(UNSAFE_DESERIALIZATION_ENV_VAR, "").strip().lower() in ("1", "true")
        _unsafe_env_snapshot = snapshot
        if snapshot:
            logger.warning(
                "{env} is set: pipeline deserialization safety is DISABLED process-wide "
                "(equivalent to passing unsafe=True on every load). Only enable this if every "
                "pipeline loaded by this process is fully trusted.",
                env=UNSAFE_DESERIALIZATION_ENV_VAR,
            )
    return snapshot


def _is_unsafe_deserialization() -> bool:
    """
    Return whether deserialization is running in unsafe mode.

    This is the single source of truth consulted by every safety check in this module. It is `True`
    when either the active deserialization context was entered with `unsafe=True`, or the process-wide
    :data:`UNSAFE_DESERIALIZATION_ENV_VAR` env var was set when it was first read (which disables all
    deserialization safety checks for the whole process — see :func:`_unsafe_env_enabled`).

    Components deserializing their own data (e.g. `OutputAdapter.from_dict`) use this to decide
    whether to honor an embedded `unsafe` flag: a serialized component may only disable its Jinja
    sandbox when the whole pipeline is being loaded in unsafe mode (`Pipeline.load(..., unsafe=True)`),
    never on its own from otherwise-untrusted data in default safe mode.
    """
    # `_unsafe_env_enabled()` first so the env snapshot is always taken on the earliest
    # check in the process, even when that check happens inside an `unsafe=True` load.
    return _unsafe_env_enabled() or _get_context().unsafe


_F = TypeVar("_F", bound=Callable[..., object])

# Attribute stamped on callables that are part of the deserializer's own machinery so that the
# resolution paths can refuse to hand them back (see `mark_deserialization_internal`).
_DESERIALIZATION_INTERNAL_ATTR = "_haystack_deserialization_internal"


def mark_deserialization_internal(func: _F) -> _F:
    """
    Mark a callable as deserializer-internal so it can never be produced by deserializing untrusted data.

    The allowlist admits the whole `haystack` namespace so Haystack can deserialize its own
    components. That also makes the deserializer's *own* interface resolvable from serialized data:
    the allowlist-administration function :func:`allow_deserialization_module` and the resolution
    helpers (`deserialize_callable`, `deserialize_type`, `import_class_by_name`).
    A hostile pipeline can register `allow_deserialization_module` as a Jinja custom filter, call it
    with `"*"` to disarm the allowlist process-wide, then use the equally-resolvable `deserialize_callable`
    to resolve and invoke `os.system`, for example.

    Stamp such callables at definition time with this decorator; the resolution paths
    (:func:`deserialize_callable`, `_import_class_by_name`) refuse to return anything carrying the
    mark. Bypassed in `unsafe=True` mode, which disables all deserialization safety checks by design.

    :param func:
        The callable to mark.
    :returns:
        The same callable, marked.
    """
    setattr(func, _DESERIALIZATION_INTERNAL_ATTR, True)
    return func


def _is_deserialization_internal(resolved: object) -> bool:
    """
    Return whether `resolved` belongs to Haystack's deserialization control plane.

    An object belongs to it in any of three ways:

    - It is stamped with :func:`mark_deserialization_internal`. This covers the resolution helpers
      that live in *other* modules (`deserialize_callable`, `deserialize_type`, `import_class_by_name`).
    - It is defined in this module (matched by `__module__`): `allow_deserialization_module` and the
      private context machinery (`_DeserializationContext`, the `_check_*`/`_get_context` helpers).
    - It is a bound method of the module-level *mutable* control-plane state — the allowlist list
      `_extra_allowed_modules` and the `_current_context` context variable. These are reachable
      through the very attribute walk the resolver performs (e.g. `_extra_allowed_modules.append`,
      `_current_context.set`); their own `__module__` is `builtins`/`None`, so they are matched
      by the identity of what they are bound to. Left reachable, they let serialized data append
      `"*"` to the allowlist or install an `unsafe` context — operating the control from within
      the very data it exists to distrust, which persists process-wide and enables a staged RCE on a
      later load.
    """
    if getattr(resolved, _DESERIALIZATION_INTERNAL_ATTR, False):
        return True
    if getattr(resolved, "__module__", None) == __name__:
        return True
    state = (_extra_allowed_modules, _current_context)
    bound_to = getattr(resolved, "__self__", None)
    return any(resolved is s or bound_to is s for s in state)


def _check_not_deserialization_internal(resolved: object, handle: str) -> None:
    """
    Reject `resolved` if it is part of the deserialization control plane.

    See :func:`_is_deserialization_internal` for what that covers.
    Used by the resolution paths (`deserialize_callable`, `_import_class_by_name`) as a companion to
    the builtin and import-primitive denylists. It refuses the allowlist-administration function, the
    resolution helpers, and the mutable allowlist/context state — all of which live in (or are
    reachable through) the allowlisted `haystack` namespace and would otherwise be resolvable from
    serialized data. Bypassed in `unsafe=True` mode, which disables all safety checks.

    :param resolved:
        The object resolved from the serialized handle.
    :param handle:
        The original serialized handle, used only for the error message.
    :raises DeserializationError:
        If `resolved` is part of the deserialization control plane.
    """
    if _is_unsafe_deserialization():
        return
    if _is_deserialization_internal(resolved):
        name = getattr(resolved, "__qualname__", None) or getattr(resolved, "__name__", None) or repr(resolved)
        raise DeserializationError(
            f"Refusing to deserialize '{handle}': it resolves to '{name}', which is part of Haystack's "
            f"deserialization control plane (its allowlist administration, mutable allowlist/context state, "
            f"or a resolution helper) and must never be produced by deserializing untrusted data — doing so "
            f"would let the data operate the deserialization allowlist against itself. If you trust the "
            f"source of this data, load it with unsafe=True to bypass deserialization safety checks."
        )


# Non-dunder attribute names that still expose an object's internals — the frame/code/closure
# accessors on functions, generators, coroutines and async generators. Dunder names (`__globals__`,
# `__dict__`, `__class__`, `__builtins__`, `__subclasses__`, ...) are matched separately by the
# `__` prefix; these have no such prefix and must be listed explicitly.
_UNSAFE_TRAVERSAL_ATTRS: frozenset[str] = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_back",
        "f_code",
        "func_globals",
        "func_code",
        "func_closure",
        "func_dict",
        "func_defaults",
    }
)


def _check_traversable_attribute(name: str, handle: str) -> None:
    """
    Reject descending into an object-internals attribute while walking a serialized handle.

    Serialized callable/class handles reference public dotted import paths (`module.Class.method`);
    they never legitimately traverse into an object's internals. Dunder attributes (`__globals__`,
    `__dict__`, `__class__`, `__builtins__`, `__subclasses__`, ...) and the frame/code accessors in
    :data:`_UNSAFE_TRAVERSAL_ATTRS` are the classic sandbox-escape gadgets — e.g. `<func>.__globals__`
    yields the defining module's live namespace, from which the allowlist state can be rewritten or
    `__builtins__` (hence `eval`/`exec`) reached, regardless of any per-object identity check. The
    module-granular allowlist does not stop this because the traversal stays inside an allowlisted
    module. Bypassed in `unsafe=True` mode, which disables all deserialization safety checks by design.

    :param name:
        The attribute name about to be resolved from the current object in the walk.
    :param handle:
        The original serialized handle, used only for the error message.
    :raises DeserializationError:
        If `name` names an object-internals attribute.
    """
    if _is_unsafe_deserialization():
        return
    if name.startswith("__") or name in _UNSAFE_TRAVERSAL_ATTRS:
        raise DeserializationError(
            f"Refusing to deserialize '{handle}': it traverses into the internal attribute '{name}', "
            f"which can expose object internals (e.g. '__globals__', '__class__', '__builtins__') and is "
            f"a known sandbox-escape gadget. If you trust the source of this data, load it with unsafe=True "
            f"to bypass deserialization safety checks."
        )


# Process-wide patterns set via allow_deserialization_module.
_extra_allowed_modules: list[str] = []


@mark_deserialization_internal
def allow_deserialization_module(pattern: str) -> None:
    """
    Add a module pattern to the process-wide deserialization allowlist.

    Once added, classes and callables from modules matching the pattern can be deserialized from YAML /
    dict representations until the process exits.

    A pattern matches a module name if:
    - The pattern contains `*`, `?` or `[` — :mod:`fnmatch` semantics are used.
    - Otherwise the pattern is treated as a prefix: a module matches if it equals the pattern or
      is a submodule of it (i.e. starts with `pattern + "."`). A trailing `.*` is stripped
      before this comparison, so `"mypkg"` and `"mypkg.*"` behave identically.

    :param pattern:
        The module pattern to allow.
    """
    if pattern not in _extra_allowed_modules:
        _extra_allowed_modules.append(pattern)


def _module_matches(module_name: str, pattern: str) -> bool:
    """Return whether `module_name` matches the given allowlist `pattern`."""
    # `pkg.*` (where the part before `.*` has no other wildcards) is treated as a prefix match —
    # matches `pkg` and any submodule. This is the most common form, and we want it to match
    # the bare top-level package too (which true fnmatch wouldn't, since `pkg.*` requires a
    # literal `.` to follow). Patterns like `j*on.*` keep their wildcards and fall through to
    # fnmatch so the semantics stay consistent.
    if pattern.endswith(".*") and not any(c in pattern[:-2] for c in "*?["):
        prefix = pattern[:-2]
        return module_name == prefix or module_name.startswith(prefix + ".")
    if any(c in pattern for c in "*?["):
        return fnmatch.fnmatchcase(module_name, pattern)
    return module_name == pattern or module_name.startswith(pattern + ".")


def _patterns_from_env() -> list[str]:
    raw = os.environ.get(DESERIALIZATION_ALLOWLIST_ENV_VAR, "")
    return [p.strip() for p in raw.split(",") if p.strip()]


def _is_module_allowed_by_application(module_name: str) -> bool:
    """Return whether `module_name` matches a pattern the application added to the allowlist itself."""
    patterns = [*_extra_allowed_modules, *_patterns_from_env(), *_get_context().extra_allowed]
    return any(_module_matches(module_name, p) for p in patterns)


def _is_module_allowed(module_name: str) -> bool:
    """Return whether `module_name` is on the active deserialization allowlist."""
    if _is_unsafe_deserialization():
        return True
    return any(_module_matches(module_name, p) for p in DEFAULT_ALLOWED_MODULES) or _is_module_allowed_by_application(
        module_name
    )


def _check_module_allowed(module_name: str) -> None:
    """Raise :class:`DeserializationError` if `module_name` is not on the allowlist."""
    if _is_module_allowed(module_name):
        return
    raise DeserializationError(
        f"Refusing to deserialize a class from module '{module_name}': the module is not on the "
        f"trusted-module allowlist. If you trust the source of this serialized data, you can either:\n"
        f"  - extend the allowlist for this call: "
        f"Pipeline.load(..., allowed_modules=['{module_name}']),\n"
        f"  - extend it process-wide via haystack.core.serialization.allow_deserialization_module"
        f"('{module_name}') or the {DESERIALIZATION_ALLOWLIST_ENV_VAR} environment variable,\n"
        f"  - or bypass the allowlist entirely: Pipeline.load(..., unsafe=True)."
    )


def _check_resolved_module_allowed(resolved: object, declared_module: str | None = None) -> None:
    """
    Gate on the module a resolved object *actually* comes from, not on the declared handle.

    The allowlist checks that run earlier in deserialization apply to the declared dotted path,
    which an attacker controls. A crafted handle can name an object re-exported as an attribute of
    an allowlisted module and thereby escape the allowlist:

    - a module: ``haystack.utils.auth.os`` resolves to the standard-library ``os`` module, because
      ``haystack.utils.auth`` does ``import os`` at module scope. The handle has the allowlisted
      ``haystack`` prefix, but the resolved object belongs to the un-allowlisted ``os`` module.
    - a class or function: ``haystack.<mod>.<Name>`` could resolve a class/function imported into
      an allowlisted module from an un-allowlisted one (e.g. a re-exported ``subprocess.Popen``).

    Checking the resolved object's real module closes both gaps. Objects without a usable
    ``__module__`` (e.g. ``functools.partial`` instances) are left to the other gates; they are not
    reachable as gadgets through an attribute walk that stays entirely inside allowlisted modules.

    :param resolved:
        The object resolved from the serialized handle.
    :param declared_module:
        The allowlisted module the object was actually resolved from (the module that was imported
        and walked). Used to accept the private implementation module that backs a public module —
        see below.
    :raises DeserializationError:
        If the resolved object's real module is not on the allowlist.
    """
    if _is_unsafe_deserialization():
        return
    # Builtins are gated separately and authoritatively — by the identity denylist
    # (`_check_not_denied_builtin`) in the callable path and by the type requirement
    # (`_check_builtin_is_type`) in the class path. They can also report a private `__module__`
    # (e.g. `open.__module__ == "_io"`), so exempt any object that is a genuine builtin (reachable
    # under its own name in the `builtins` module) from the module check to avoid shadowing those
    # gates. This exemption cannot widen access: a dangerous builtin is still stopped downstream.
    name = getattr(resolved, "__name__", None)
    if isinstance(name, str) and getattr(builtins, name, None) is resolved:
        return
    # Modules carry their identity in `__name__`, not `__module__`.
    module_name = resolved.__name__ if isinstance(resolved, ModuleType) else getattr(resolved, "__module__", None)
    if not (isinstance(module_name, str) and module_name):
        return
    if _is_module_allowed(module_name):
        return
    # Private implementation module backing an allowlisted public module: a symbol legitimately
    # exposed by an allowlisted module can report a private `__module__` — e.g. `operator.add`
    # resolves to `_operator.add`, `io.StringIO` to `_io.StringIO`. Accept it only when the private
    # module is the C accelerator of the *same* allowlisted module the object was resolved from
    # (`_operator` backs `operator`, `_io` backs `io`). This never admits a public, un-allowlisted
    # module such as `os` or `subprocess`, so the escape gadgets stay blocked.
    if (
        declared_module is not None
        and module_name.lstrip("_") == declared_module
        and _is_module_allowed(declared_module)
    ):
        return
    _check_module_allowed(module_name)


def _is_denied_builtin(resolved: object) -> bool:
    """
    Return whether `resolved` is one of the builtins denied for callable deserialization.

    Matches by identity (not membership) so an unhashable resolved object never raises.
    """
    return any(resolved is denied for denied in _DENIED_BUILTIN_OBJECTS)


def _check_not_denied_builtin(resolved: object, handle: str) -> None:
    """
    Reject `resolved` if it is a builtin callable that is unsafe to resolve from serialized data.

    Used by the callable-resolution path (`deserialize_callable`). Raises
    :class:`DeserializationError` for the primitives in :data:`_DENIED_BUILTIN_NAMES`, which can
    execute code, import modules, touch the filesystem, or escape via attribute/namespace access.
    The block applies even though `builtins` is on the allowlist, because the allowlist is
    module-granular. It is intentionally bypassed in `unsafe=True` mode, which disables all
    deserialization safety checks by design.

    :param resolved:
        The object resolved from the serialized handle.
    :param handle:
        The original serialized handle, used only for the error message.
    """
    if _is_unsafe_deserialization():
        return
    if _is_denied_builtin(resolved):
        name = getattr(resolved, "__name__", str(resolved))
        raise DeserializationError(
            f"Refusing to deserialize '{handle}': it resolves to the builtin '{name}', which is "
            f"blocked because it can be used to execute code, import modules, access the "
            f"filesystem, or escape via attribute access. If you trust the source of this data, "
            f"load it with unsafe=True to bypass deserialization safety checks."
        )


def _check_not_denied_callable(resolved: object, handle: str) -> None:
    """
    Reject `resolved` if it is an import primitive that is unsafe to resolve from serialized data.

    Used by the callable-resolution path (`deserialize_callable`) as a companion to
    :func:`_check_not_denied_builtin`. It blocks the non-builtin import primitives in
    :data:`_DENIED_CALLABLE_OBJECTS` / :data:`_DENIED_CALLABLE_QUALNAMES` (e.g.
    `importlib.import_module`, `haystack.utils.type_serialization.thread_safe_import`), which are
    functionally equivalent to the already-denied builtin `__import__` and can load any module as a
    gateway to code execution. Bypassed in `unsafe=True` mode, which disables all safety checks.

    :param resolved:
        The object resolved from the serialized handle.
    :param handle:
        The original serialized handle, used only for the error message.
    """
    if _is_unsafe_deserialization():
        return
    ident = (getattr(resolved, "__module__", ""), getattr(resolved, "__qualname__", ""))
    if any(resolved is denied for denied in _DENIED_CALLABLE_OBJECTS) or ident in _DENIED_CALLABLE_QUALNAMES:
        raise DeserializationError(
            f"Refusing to deserialize '{handle}': it resolves to an import primitive that can load "
            f"arbitrary modules (equivalent to the blocked builtin '__import__'), which is a gateway "
            f"to code execution. If you trust the source of this data, load it with unsafe=True to "
            f"bypass deserialization safety checks."
        )


def _is_listed_callable(resolved: object) -> bool:
    """
    Return whether `resolved` is one of the callables in :data:`_DESERIALIZABLE_CALLABLES`.

    The list names its callables, because this module cannot import the modules that define them (they
    import this one). The match is still by identity: the listed name must lead to `resolved` itself, so
    an object that only reports a listed name (a `functools.wraps` wrapper, for example) does not pass.
    """
    ident = (getattr(resolved, "__module__", None), getattr(resolved, "__qualname__", None))
    if ident not in _DESERIALIZABLE_CALLABLES:
        return False
    return getattr(sys.modules.get(ident[0]), ident[1], None) is resolved


def _check_callable_deserializable(resolved: object, handle: str, declared_module: str) -> None:
    """
    Reject `resolved` unless the application vouched for its module or Haystack lists it as deserializable.

    Used by the callable-resolution path (`deserialize_callable`) after the module and denylist checks. A
    callable passes when its real module matches a pattern the application added to the allowlist, or when
    it is listed in :data:`_DESERIALIZABLE_CALLABLES`. Every other callable of the default-allowlisted
    packages is refused, as is a callable that reports no module at all. Bypassed in `unsafe=True` mode,
    which disables all safety checks.

    :param resolved:
        The callable resolved from the serialized handle.
    :param handle:
        The original serialized handle, used only for the error message.
    :param declared_module:
        The allowlisted module the callable was resolved from. Used to accept the private implementation
        module that backs a module the application allowlisted, as in
        :func:`_check_resolved_module_allowed`.
    :raises DeserializationError:
        If the callable is neither vouched for by the application nor listed.
    """
    if _is_unsafe_deserialization() or _is_listed_callable(resolved):
        return
    module_name = getattr(resolved, "__module__", None)
    if isinstance(module_name, str) and module_name:
        if _is_module_allowed_by_application(module_name):
            return
        if module_name.lstrip("_") == declared_module and _is_module_allowed_by_application(declared_module):
            return
    raise DeserializationError(
        f"Refusing to deserialize '{handle}' as a callable: from the modules on the default allowlist, "
        f"serialized data can only name the few callables Haystack serializes itself, such as "
        f"'print_streaming_chunk', and functions decorated with '@tool' or '@hook'. To use another callable, "
        f"wrap it in a function in a module of your own and add that module to the allowlist, for example "
        f"with Pipeline.load(..., allowed_modules=['mypkg']); allowlisting a module trusts every callable in "
        f"it. If you trust the source of this data, load it with unsafe=True to bypass deserialization "
        f"safety checks."
    )


def _check_builtin_is_type(resolved: object, handle: str) -> None:
    """
    Reject a `builtins` member resolved in a type/class context that is not a `type`.

    Used by `deserialize_type` and `import_class_by_name`, which resolve type annotations and class
    references — always classes. Requiring the resolved `builtins` member to be a `type` lets every
    builtin type through (e.g. `str`, `memoryview`) while rejecting every builtin *function* (e.g.
    `eval`, `exec`, `getattr`), with no denylist to maintain. Bypassed in `unsafe=True` mode.

    :param resolved:
        The object resolved from the serialized handle.
    :param handle:
        The original serialized handle, used only for the error message.
    """
    if _is_unsafe_deserialization():
        return
    if not isinstance(resolved, type):
        raise DeserializationError(
            f"Refusing to deserialize '{handle}': it resolves to a builtin that is not a type and "
            f"cannot be used as a type annotation or class reference. If you trust the source of "
            f"this data, load it with unsafe=True to bypass deserialization safety checks."
        )


@contextmanager
def _deserialization_context(allowed_modules: Iterable[str] | None = None, unsafe: bool = False) -> Iterator[None]:
    """
    Context manager that activates a per-call deserialization context.

    Patterns from `allowed_modules` are appended to the parent context's patterns, and `unsafe`
    is OR-ed with the parent's `unsafe` flag — so this never narrows the active permissions.
    The previous context is restored on exit.
    """
    parent = _get_context()
    extra = parent.extra_allowed + (tuple(allowed_modules) if allowed_modules else ())
    merged_unsafe = parent.unsafe or unsafe
    token = _current_context.set(_DeserializationContext(extra_allowed=extra, unsafe=merged_unsafe))
    try:
        yield
    finally:
        _current_context.reset(token)
