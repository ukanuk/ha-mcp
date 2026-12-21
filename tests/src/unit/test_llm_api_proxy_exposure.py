"""Call proxies must not dispatch a tool Assist has hidden.

With Tool Search on, the proxies are Assist's route to unpinned tools.
The server proxy checks the target's category, not LLM-API exposure, so
the component has to refuse a hidden target before forwarding.
"""

from __future__ import annotations

import json

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm

from custom_components.ha_mcp_tools.const import EXPOSURE_FULL, EXPOSURE_TOOL_SEARCH

from ._llm_api_server import ServedTool, api_instance, call, payload, serve, tool_named

pytestmark = pytest.mark.usefixtures("socket_enabled")


def _lead(prefix: str) -> str:
    return f"ha{prefix}_" if prefix else "ha_"


def _catalog(prefix: str) -> list[ServedTool]:
    lead = _lead(prefix)
    return [
        ServedTool(f"{lead}search", pinned=True),
        ServedTool(f"{lead}get_state", description="Get entity state"),
        ServedTool(f"{lead}restart", exposed=False),
        ServedTool(f"{lead}call_read_tool", pinned=True),
        ServedTool(f"{lead}call_write_tool", pinned=True),
    ]


def _proxy_args(target: str, arguments: object) -> dict[str, object]:
    return {"name": target, "arguments": arguments}


async def _invoke_proxy(
    hass: HomeAssistant,
    *,
    mode: str,
    via_call_tool: bool,
    proxy: str,
    arguments: dict[str, object] | str,
) -> tuple[llm.ToolResult, list[tuple[str, dict[str, object]]]]:
    async with serve(_catalog("7" if proxy.startswith("ha7_") else "")) as srv:
        instance = await api_instance(hass, srv.port, mode)
        if via_call_tool:
            result = await call(
                hass,
                tool_named(instance, "ha_call_tool"),
                {"name": proxy, "arguments": arguments},
            )
        else:
            result = await call(hass, tool_named(instance, proxy), arguments)
        return result, list(srv.calls)


@pytest.mark.parametrize("prefix", ["", "7"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("mode", "via_call_tool"),
    [
        (EXPOSURE_TOOL_SEARCH, True),
        (EXPOSURE_TOOL_SEARCH, False),
        (EXPOSURE_FULL, False),
    ],
)
async def test_an_exposed_unpinned_target_runs_through_the_proxy(
    hass: HomeAssistant,
    prefix: str,
    nested: bool,
    mode: str,
    via_call_tool: bool,
) -> None:
    lead = _lead(prefix)
    proxy = f"{lead}call_read_tool"
    inner = _proxy_args(f"{lead}get_state", {"entity_id": "sun.sun"})
    arguments = _proxy_args(proxy, inner) if nested else inner
    result, calls = await _invoke_proxy(
        hass,
        mode=mode,
        via_call_tool=via_call_tool,
        proxy=proxy,
        arguments=arguments,
    )

    assert result.error is False
    assert calls == [(proxy, arguments)]


@pytest.mark.parametrize("prefix", ["", "7"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("mode", "via_call_tool"),
    [
        (EXPOSURE_TOOL_SEARCH, True),
        (EXPOSURE_TOOL_SEARCH, False),
        (EXPOSURE_FULL, False),
    ],
)
async def test_a_hidden_target_is_refused_through_the_proxy(
    hass: HomeAssistant,
    prefix: str,
    nested: bool,
    mode: str,
    via_call_tool: bool,
) -> None:
    lead = _lead(prefix)
    target = f"{lead}restart"
    proxy = f"{lead}call_write_tool"
    inner = _proxy_args(target, {"confirm": True})
    arguments = _proxy_args(proxy, inner) if nested else inner
    result, calls = await _invoke_proxy(
        hass,
        mode=mode,
        via_call_tool=via_call_tool,
        proxy=proxy,
        arguments=arguments,
    )

    assert calls == []
    assert result.error is True
    assert payload(result)["error"] == f"Unknown tool '{target}'."


async def test_a_canonical_target_matches_a_prefixed_exposed_name(
    hass: HomeAssistant,
) -> None:
    """The catalog may advertise ``ha7_get_state`` while the proxy call
    names ``ha_get_state``. Exposure compares the canonical names."""
    proxy = "ha7_call_read_tool"
    arguments = _proxy_args("ha_get_state", {"entity_id": "sun.sun"})
    result, calls = await _invoke_proxy(
        hass,
        mode=EXPOSURE_TOOL_SEARCH,
        via_call_tool=True,
        proxy=proxy,
        arguments=arguments,
    )

    assert result.error is False
    assert calls == [(proxy, arguments)]


@pytest.mark.parametrize("prefix", ["", "7"])
@pytest.mark.parametrize("via_call_tool", [True, False])
async def test_a_json_string_envelope_still_checks_the_target(
    hass: HomeAssistant, prefix: str, via_call_tool: bool
) -> None:
    """Core forwards tool arguments as given, and the server parses a JSON
    string. A hidden target inside that string must not skip the check, and
    an exposed target behind a nested string envelope must still run."""
    lead = _lead(prefix)
    mode = EXPOSURE_TOOL_SEARCH if via_call_tool else EXPOSURE_FULL
    read_proxy = f"{lead}call_read_tool"
    write_proxy = f"{lead}call_write_tool"
    exposed = f"{lead}get_state"
    hidden = f"{lead}restart"
    exposed_inner = _proxy_args(exposed, {"entity_id": "sun.sun"})
    hidden_inner = _proxy_args(hidden, {"confirm": True})
    exposed_nested = _proxy_args(read_proxy, json.dumps(exposed_inner))
    hidden_nested = _proxy_args(write_proxy, json.dumps(hidden_inner))
    hidden_args = json.dumps(hidden_inner)

    hidden_result, hidden_calls = await _invoke_proxy(
        hass,
        mode=mode,
        via_call_tool=via_call_tool,
        proxy=write_proxy,
        arguments=hidden_args,
    )
    exposed_result, exposed_calls = await _invoke_proxy(
        hass,
        mode=mode,
        via_call_tool=via_call_tool,
        proxy=read_proxy,
        arguments=exposed_nested,
    )
    nested_hidden_result, nested_hidden_calls = await _invoke_proxy(
        hass,
        mode=mode,
        via_call_tool=via_call_tool,
        proxy=write_proxy,
        arguments=hidden_nested,
    )

    assert hidden_calls == []
    assert hidden_result.error is True
    assert payload(hidden_result)["error"] == f"Unknown tool '{hidden}'."
    assert exposed_result.error is False
    assert exposed_calls == [
        (read_proxy, _proxy_args(read_proxy, exposed_inner)),
    ]
    assert nested_hidden_calls == []
    assert nested_hidden_result.error is True
    assert payload(nested_hidden_result)["error"] == f"Unknown tool '{hidden}'."


@pytest.mark.parametrize("prefix", ["", "7"])
@pytest.mark.parametrize("via_call_tool", [True, False])
async def test_an_exposed_target_runs_from_a_json_string(
    hass: HomeAssistant, prefix: str, via_call_tool: bool
) -> None:
    lead = _lead(prefix)
    proxy = f"{lead}call_read_tool"
    inner = _proxy_args(f"{lead}get_state", {"entity_id": "sun.sun"})
    result, calls = await _invoke_proxy(
        hass,
        mode=EXPOSURE_TOOL_SEARCH if via_call_tool else EXPOSURE_FULL,
        via_call_tool=via_call_tool,
        proxy=proxy,
        arguments=json.dumps(inner),
    )

    assert result.error is False
    assert calls == [(proxy, inner)]


@pytest.mark.parametrize("prefix", ["", "7"])
@pytest.mark.parametrize("via_call_tool", [True, False])
@pytest.mark.parametrize("nested", [False, True])
async def test_a_malformed_proxy_envelope_does_not_reach_the_server(
    hass: HomeAssistant, prefix: str, via_call_tool: bool, nested: bool
) -> None:
    lead = _lead(prefix)
    proxy = f"{lead}call_write_tool"
    arguments: dict[str, object] | str = (
        _proxy_args(proxy, "{not json") if nested else "{not json"
    )
    result, calls = await _invoke_proxy(
        hass,
        mode=EXPOSURE_TOOL_SEARCH if via_call_tool else EXPOSURE_FULL,
        via_call_tool=via_call_tool,
        proxy=proxy,
        arguments=arguments,
    )

    assert calls == []
    assert result.error is True


@pytest.mark.parametrize("prefix", ["", "7"])
async def test_call_tool_accepts_the_canonical_name_of_an_exposed_tool(
    hass: HomeAssistant, prefix: str
) -> None:
    lead = _lead(prefix)
    async with serve(_catalog(prefix)) as srv:
        instance = await api_instance(hass, srv.port, EXPOSURE_TOOL_SEARCH)
        result = await call(
            hass,
            tool_named(instance, "ha_call_tool"),
            {"name": "ha_get_state", "arguments": {"entity_id": "sun.sun"}},
        )
        hidden = await call(
            hass,
            tool_named(instance, "ha_call_tool"),
            {"name": "ha_restart", "arguments": {"confirm": True}},
        )

    assert result.error is False
    assert srv.calls == [(f"{lead}get_state", {"entity_id": "sun.sun"})]
    assert hidden.error is True
    assert payload(hidden)["error"] == "Unknown tool 'ha_restart'."
