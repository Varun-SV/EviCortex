"""Dependency-free Model Context Protocol (MCP) server for EviCortex.

Run it with ``evicortex mcp --database PATH --namespace NAME``.  The server speaks
JSON-RPC 2.0 over stdio, one message per line, and exposes the tools from
:mod:`evicortex.tools`.  Any MCP host can launch it: Claude Desktop, Claude Code,
ChatGPT/Codex, Gemini CLI, Kimi Code, Cursor, VS Code, Windsurf, Zed and others.

Both MCP generations are supported on the same connection:

* the ``initialize`` handshake used by protocol versions 2024-11-05 through
  2025-11-25, and
* the stateless 2026-07-28 revision, where every request carries its protocol
  version in ``_meta`` and ``server/discover`` replaces the handshake.

Only stdout carries protocol messages; diagnostics go to stderr.  The database and
namespace are fixed when the process starts and cannot be changed by the model.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Final, Mapping, TextIO

from . import __version__
from .tools import MemoryToolkit, UnknownToolError, mcp_tools

LATEST_PROTOCOL_VERSION: Final = "2026-07-28"
HANDSHAKE_PROTOCOL_VERSIONS: Final = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
SUPPORTED_PROTOCOL_VERSIONS: Final = (LATEST_PROTOCOL_VERSION, *HANDSHAKE_PROTOCOL_VERSIONS)
SERVER_NAME: Final = "evicortex"
MAX_MESSAGE_BYTES: Final = 16 * 1024 * 1024
_META_VERSION: Final = "io.modelcontextprotocol/protocolVersion"
_META_SERVER_INFO: Final = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR: Final = -32700
INVALID_REQUEST: Final = -32600
METHOD_NOT_FOUND: Final = -32601
INVALID_PARAMS: Final = -32602
INTERNAL_ERROR: Final = -32603
UNSUPPORTED_PROTOCOL_VERSION: Final = -32022


class _RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _server_info() -> dict[str, str]:
    return {"name": SERVER_NAME, "title": "EviCortex memory", "version": __version__}


class MCPServer:
    """Handle MCP JSON-RPC messages for one :class:`MemoryToolkit`."""

    def __init__(self, toolkit: MemoryToolkit) -> None:
        self.toolkit = toolkit
        self.instructions = toolkit.system_prompt

    # -- message handling -------------------------------------------------

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Return the response for one decoded message, or ``None`` for a notification."""

        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "expected a JSON-RPC 2.0 object")
        method = message.get("method")
        request_id = message.get("id")
        is_notification = "id" not in message
        if not isinstance(method, str):
            if is_notification or "result" in message or "error" in message:
                # A response to a server request; this server never sends requests.
                return None
            return _error(request_id, INVALID_REQUEST, "missing method")
        params = message.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise _RPCError(INVALID_PARAMS, "params must be an object")
            result = self._dispatch(method, params)
        except _RPCError as error:
            if is_notification:
                return None
            return _error(request_id, error.code, error.message, error.data)
        except Exception as error:  # pragma: no cover - defensive last resort
            print(f"evicortex mcp: internal error: {error!r}", file=sys.stderr)
            if is_notification:
                return None
            return _error(request_id, INTERNAL_ERROR, "internal server error")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if method.startswith("notifications/"):
            return {}
        if method == "initialize":
            return self._initialize(params)
        modern = self._modern_version(params)
        if method == "server/discover":
            result = self._discover()
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": mcp_tools(include_write=self.toolkit.allow_write)}
            if modern:
                result.update(ttlMs=3_600_000, cacheScope="private")
        elif method == "tools/call":
            result = self._call_tool(params)
        elif method in ("resources/list", "prompts/list"):
            result = {method.split("/")[0]: []}
        else:
            raise _RPCError(METHOD_NOT_FOUND, f"method not found: {method}")
        if modern:
            result["resultType"] = "complete"
            meta = result.setdefault("_meta", {})
            meta[_META_SERVER_INFO] = _server_info()
        return result

    def _modern_version(self, params: Mapping[str, Any]) -> bool:
        meta = params.get("_meta")
        if not isinstance(meta, Mapping) or _META_VERSION not in meta:
            return False
        version = meta[_META_VERSION]
        if version == LATEST_PROTOCOL_VERSION:
            return True
        if version in HANDSHAKE_PROTOCOL_VERSIONS:
            return False
        raise _RPCError(
            UNSUPPORTED_PROTOCOL_VERSION,
            f"unsupported protocol version: {version}",
            {"supported": list(SUPPORTED_PROTOCOL_VERSIONS), "requested": version},
        )

    def _initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        version = (
            requested
            if requested in HANDSHAKE_PROTOCOL_VERSIONS
            else HANDSHAKE_PROTOCOL_VERSIONS[0]
        )
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": _server_info(),
            "instructions": self.instructions,
        }

    def _discover(self) -> dict[str, Any]:
        return {
            "supportedVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "capabilities": {"tools": {"listChanged": False}},
            "instructions": self.instructions,
            "ttlMs": 3_600_000,
            "cacheScope": "private",
        }

    def _call_tool(self, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _RPCError(INVALID_PARAMS, "tools/call requires a string 'name'")
        arguments = params.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise _RPCError(INVALID_PARAMS, "tools/call 'arguments' must be an object")
        try:
            outcome = self.toolkit.call(name, arguments)
        except UnknownToolError:
            raise _RPCError(INVALID_PARAMS, f"unknown tool: {name}") from None
        text = json.dumps(outcome, ensure_ascii=False, separators=(",", ":"))
        return {
            "content": [{"type": "text", "text": text}],
            "structuredContent": outcome,
            "isError": not outcome["ok"],
        }

    # -- transport --------------------------------------------------------

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """Serve newline-delimited JSON-RPC until stdin closes."""

        source = sys.stdin if stdin is None else stdin
        sink = sys.stdout if stdout is None else stdout
        for line in source:
            if not line.strip():
                continue
            if len(line.encode("utf-8", errors="replace")) > MAX_MESSAGE_BYTES:
                response: Any = _error(None, INVALID_REQUEST, "message too large")
            else:
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as error:
                    response = _error(None, PARSE_ERROR, f"parse error: {error.msg}")
                else:
                    if isinstance(message, list):
                        # JSON-RPC batches were used by protocol 2025-03-26 only.
                        replies = [r for r in map(self.handle, message) if r is not None]
                        response = replies or None
                    else:
                        response = self.handle(message)
            if response is not None:
                sink.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")))
                sink.write("\n")
                sink.flush()


def _error(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def serve_stdio(
    database: str,
    *,
    namespace: str,
    allow_write: bool = True,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Open ``database`` and serve MCP over stdio until the client disconnects."""

    with MemoryToolkit.open(database, namespace=namespace, allow_write=allow_write) as toolkit:
        MCPServer(toolkit).serve(stdin=stdin, stdout=stdout)


__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "MCPServer",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "serve_stdio",
]
