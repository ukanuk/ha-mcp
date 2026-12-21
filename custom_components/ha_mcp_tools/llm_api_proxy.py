"""Assist call-proxy envelopes and the names they dispatch.

The component cannot import the server package, so these helpers repeat the
proxy-name and JSON-string rules the categorized call proxies apply.
"""

from __future__ import annotations

import copy
import json
from typing import Any

# A proxy call whose arguments cannot be read. Distinct from None, which means
# the call is not a proxy dispatch.
UNREADABLE_PROXY_TARGET = ""


def canonical_assist_name(name: str) -> str:
    """Map an exposed ``ha<digit>_*`` name to the canonical ``ha_*`` name."""
    if (
        len(name) > 4
        and name.startswith("ha")
        and name[2] in "0123456789"
        and name[3] == "_"
    ):
        return f"ha_{name[4:]}"
    return name


def tool_suffix(name: str) -> str | None:
    """Return the suffix after ``ha_`` or ``ha<digit>_``, else None."""
    if name.startswith("ha_"):
        return name[3:]
    if (
        len(name) > 4
        and name.startswith("ha")
        and name[2] in "0123456789"
        and name[3] == "_"
    ):
        return name[4:]
    return None


def is_server_search_tool(name: str) -> bool:
    """True for the server's search tool, prefixed or not."""
    return tool_suffix(name) == "search_tools"


def is_call_proxy(name: str) -> bool:
    """True for a categorized call proxy, prefixed or not."""
    return tool_suffix(name) in (
        "call_read_tool",
        "call_write_tool",
        "call_delete_tool",
    )


def coerce_proxy_arguments(arguments: Any) -> dict[str, Any] | None:
    """Return proxy arguments as a dict, parsing a JSON string when needed.

    None means the value cannot be read as an object. The server does the
    same parse before it dispatches, so the exposure check has to see the
    same object.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError, RecursionError:
            return None
    if isinstance(arguments, dict):
        return arguments
    return None


def normalized_proxy_envelope(arguments: Any) -> dict[str, Any] | None:
    """Parse a proxy envelope and every nested string envelope inside it.

    The returned object is a copy, so rewriting a nested JSON string does
    not mutate the caller's arguments. None means some envelope could not
    be read as an object.
    """
    parsed = coerce_proxy_arguments(arguments)
    if parsed is None:
        return None
    root = copy.deepcopy(parsed)
    current = root
    while is_call_proxy(str(current.get("name", ""))):
        nested = current.get("arguments")
        if isinstance(nested, str):
            nested = coerce_proxy_arguments(nested)
            if nested is None:
                return None
            current["arguments"] = nested
        if not (
            isinstance(nested, dict)
            and isinstance(nested.get("name"), str)
            and "arguments" in nested
        ):
            break
        current = nested
    return root


def dispatched_proxy_target(name: str, arguments: Any) -> str | None:
    """Return the tool a call proxy will dispatch, after nested envelopes.

    ``UNREADABLE_PROXY_TARGET`` means the envelope could not be read, so the
    call must be refused rather than forwarded. The server unwraps
    ``name``/``arguments`` when a proxy is called with another proxy envelope,
    and it parses a JSON string at each of those steps.
    """
    if not is_call_proxy(name):
        return None
    parsed = normalized_proxy_envelope(arguments)
    if parsed is None:
        return UNREADABLE_PROXY_TARGET
    target = parsed.get("name")
    if not isinstance(target, str) or not target:
        return None
    nested = parsed.get("arguments")
    while (
        is_call_proxy(target)
        and isinstance(nested, dict)
        and isinstance(nested.get("name"), str)
        and "arguments" in nested
    ):
        target = nested["name"]
        nested = nested.get("arguments")
    return target


def target_is_exposed(name: str, exposed: set[str]) -> bool:
    """Whether ``name`` matches an exposed tool after canonicalizing both."""
    wanted = canonical_assist_name(name)
    return any(canonical_assist_name(item) == wanted for item in exposed)


def exposed_tool_name(name: str, exposed: set[str]) -> str:
    """Return the catalog name for ``name``, or ``name`` when none matches."""
    wanted = canonical_assist_name(name)
    return next(
        (item for item in exposed if canonical_assist_name(item) == wanted),
        name,
    )


def forwarded_proxy_arguments(name: str, arguments: Any) -> dict[str, Any] | None:
    """Arguments to send for a call, or None when they cannot be read.

    A proxy call is parsed and its nested string envelopes rewritten, so the
    forwarded call carries the same object the exposure check read. Any other
    tool still requires a dict.
    """
    if not is_call_proxy(name):
        return arguments if isinstance(arguments, dict) else None
    return normalized_proxy_envelope(arguments)
