"""B.5.2 (п.3): MCP stdio-сервер — -32700 на битом JSON без падения процесса,
ошибки тулов в result с isError=True, актуальная версия протокола."""

from __future__ import annotations

from pathlib import Path

import pytest

import kristina_brain
from kristina_brain import AsyncSQLiteStateStore, BrainEngine
from kristina_brain._version import __version__
from kristina_brain.mcp_server import BrainMCPServer, parse_request_line


def test_parse_request_line_32700_on_bad_json() -> None:
    req, err = parse_request_line("{битый JSON")
    assert req is None
    assert err is not None
    assert err["error"]["code"] == -32700
    assert err["id"] is None


def test_parse_request_line_32600_on_non_object() -> None:
    req, err = parse_request_line("[1, 2, 3]")
    assert req is None
    assert err is not None
    assert err["error"]["code"] == -32600


def test_parse_request_line_ok() -> None:
    req, err = parse_request_line('{"jsonrpc": "2.0", "id": 1, "method": "ping"}')
    assert err is None
    assert req == {"jsonrpc": "2.0", "id": 1, "method": "ping"}


@pytest.mark.asyncio
async def test_initialize_advertises_protocol_and_single_version(tmp_path: Path) -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "mcp.db"))
    await engine.start()
    try:
        server = BrainMCPServer(engine)
        resp = await server.handle_rpc(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        assert resp is not None
        result = resp["result"]
        assert result["protocolVersion"] == "2025-06-18"
        assert result["serverInfo"]["version"] == __version__
        assert kristina_brain.__version__ == __version__
        assert len(__version__.split(".")) == 3
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_tools_call_error_is_result_level(tmp_path: Path) -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "mcp_err.db"))
    await engine.start()
    try:
        server = BrainMCPServer(engine)
        resp = await server.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            }
        )
        assert resp is not None
        assert "error" not in resp, "ошибка тула — не ошибка протокола"
        assert resp["result"]["isError"] is True
        assert "Tool error" in resp["result"]["content"][0]["text"]

        ok = await server.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "brain_shadow_summary", "arguments": {}},
            }
        )
        assert ok is not None
        assert ok["result"]["isError"] is False
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_unknown_method_is_32601(tmp_path: Path) -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "mcp_404.db"))
    await engine.start()
    try:
        server = BrainMCPServer(engine)
        resp = await server.handle_rpc(
            {"jsonrpc": "2.0", "id": 2, "method": "resources/list"}
        )
        assert resp is not None
        assert resp["error"]["code"] == -32601
    finally:
        await engine.shutdown()
