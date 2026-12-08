from __future__ import annotations

from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evicortex import EviCortex
from evicortex.cli import main
from evicortex.mcp import LATEST_PROTOCOL_VERSION, MCPServer
from evicortex.tools import MemoryToolkit

MODERN_META = {"io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION}


def request(request_id: int, method: str, params: dict | None = None) -> dict:
    message: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


class MCPServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = EviCortex.open(":memory:")
        self.addCleanup(self.memory.close)
        self.server = MCPServer(MemoryToolkit(self.memory, namespace="team/demo"))

    def test_handshake_negotiates_a_supported_version(self) -> None:
        response = self.server.handle(
            request(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
        )
        assert response is not None
        result = response["result"]
        self.assertEqual(result["protocolVersion"], "2025-06-18")
        self.assertEqual(result["serverInfo"]["name"], "evicortex")
        self.assertIn("tools", result["capabilities"])
        self.assertIn("memory_recall", result["instructions"])

        unknown = self.server.handle(request(2, "initialize", {"protocolVersion": "1.0"}))
        assert unknown is not None
        self.assertEqual(unknown["result"]["protocolVersion"], "2025-11-25")

    def test_notifications_get_no_response(self) -> None:
        self.assertIsNone(
            self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "tools/list"}))

    def test_stateless_discover_and_list(self) -> None:
        response = self.server.handle(request(1, "server/discover", {"_meta": MODERN_META}))
        assert response is not None
        result = response["result"]
        self.assertEqual(result["resultType"], "complete")
        self.assertIn(LATEST_PROTOCOL_VERSION, result["supportedVersions"])
        self.assertEqual(
            result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "evicortex"
        )
        listed = self.server.handle(request(2, "tools/list", {"_meta": MODERN_META}))
        assert listed is not None
        self.assertEqual(listed["result"]["resultType"], "complete")
        self.assertIn("ttlMs", listed["result"])

    def test_legacy_results_carry_no_modern_fields(self) -> None:
        listed = self.server.handle(request(1, "tools/list"))
        assert listed is not None
        self.assertNotIn("resultType", listed["result"])
        names = [tool["name"] for tool in listed["result"]["tools"]]
        self.assertEqual(
            names, ["memory_recall", "memory_expand", "memory_remember", "memory_stats"]
        )

    def test_unsupported_modern_version(self) -> None:
        response = self.server.handle(
            request(
                1,
                "tools/list",
                {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}},
            )
        )
        assert response is not None
        self.assertEqual(response["error"]["code"], -32022)
        self.assertIn(LATEST_PROTOCOL_VERSION, response["error"]["data"]["supported"])

    def test_tool_call_round_trip(self) -> None:
        saved = self.server.handle(
            request(
                1,
                "tools/call",
                {
                    "name": "memory_remember",
                    "arguments": {"content": "The demo moved to Thursday."},
                },
            )
        )
        assert saved is not None
        self.assertFalse(saved["result"]["isError"])
        memory_id = saved["result"]["structuredContent"]["memory_id"]
        self.assertEqual(
            json.loads(saved["result"]["content"][0]["text"]),
            saved["result"]["structuredContent"],
        )

        recalled = self.server.handle(
            request(
                2,
                "tools/call",
                {"name": "memory_recall", "arguments": {"query": "When is the demo?"}},
            )
        )
        assert recalled is not None
        self.assertIn(memory_id, recalled["result"]["structuredContent"]["evidence_ids"])

    def test_tool_errors(self) -> None:
        bad_args = self.server.handle(
            request(1, "tools/call", {"name": "memory_expand", "arguments": {}})
        )
        assert bad_args is not None
        self.assertTrue(bad_args["result"]["isError"])

        unknown = self.server.handle(request(2, "tools/call", {"name": "rm_rf"}))
        assert unknown is not None
        self.assertEqual(unknown["error"]["code"], -32602)

        method = self.server.handle(request(3, "sampling/createMessage", {}))
        assert method is not None
        self.assertEqual(method["error"]["code"], -32601)

        invalid = self.server.handle({"id": 4, "method": "tools/list"})
        assert invalid is not None
        self.assertEqual(invalid["error"]["code"], -32600)

    def test_serve_handles_lines_batches_and_garbage(self) -> None:
        lines = [
            json.dumps(request(1, "ping")),
            "",
            "not json",
            json.dumps([request(2, "ping"), {"jsonrpc": "2.0", "method": "notifications/x"}]),
        ]
        stdout = StringIO()
        self.server.serve(stdin=StringIO("\n".join(lines) + "\n"), stdout=stdout)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(replies[0], {"jsonrpc": "2.0", "id": 1, "result": {}})
        self.assertEqual(replies[1]["error"]["code"], -32700)
        self.assertEqual(replies[2], [{"jsonrpc": "2.0", "id": 2, "result": {}}])


class MCPCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.database = str(Path(self.temporary.name) / "memory.sqlite3")

    def test_cli_mcp_read_only(self) -> None:
        stdin = StringIO(
            json.dumps(request(1, "tools/list"))
            + "\n"
            + json.dumps(
                request(
                    2, "tools/call", {"name": "memory_remember", "arguments": {"content": "x"}}
                )
            )
            + "\n"
        )
        stdout = StringIO()
        code = main(
            ["mcp", "--database", self.database, "--namespace", "n", "--read-only"],
            stdin=stdin,
            stdout=stdout,
            stderr=StringIO(),
        )
        self.assertEqual(code, 0)
        listed, refused = [json.loads(line) for line in stdout.getvalue().splitlines()]
        names = [tool["name"] for tool in listed["result"]["tools"]]
        self.assertNotIn("memory_remember", names)
        self.assertEqual(refused["error"]["code"], -32602)

    def test_cli_mcp_rejects_missing_directory(self) -> None:
        stderr = StringIO()
        code = main(
            ["mcp", "--database", str(Path(self.temporary.name) / "no" / "db"), "--namespace", "n"],
            stdin=StringIO(),
            stdout=StringIO(),
            stderr=stderr,
        )
        self.assertEqual(code, 2)
        self.assertIn("does not exist", stderr.getvalue())

    def test_cli_tools_prints_each_format(self) -> None:
        for name in ("openai", "anthropic", "gemini", "mcp", "openai-responses", "neutral"):
            stdout = StringIO()
            code = main(["tools", "--format", name], stdout=stdout)
            self.assertEqual(code, 0)
            self.assertIsInstance(json.loads(stdout.getvalue()), list)

    def test_real_subprocess_stdio_session(self) -> None:
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ)
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        messages = [
            request(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {}}),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            request(
                2,
                "tools/call",
                {"name": "memory_remember", "arguments": {"content": "Grüße aus Köln ☕"}},
            ),
            request(3, "tools/call", {"name": "memory_recall", "arguments": {"query": "Köln"}}),
        ]
        completed = subprocess.run(
            [sys.executable, "-m", "evicortex", "mcp", "--database", self.database,
             "--namespace", "n"],
            input="".join(json.dumps(m, ensure_ascii=False) + "\n" for m in messages).encode(),
            capture_output=True,
            env=env,
            timeout=60,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        replies = [json.loads(line) for line in completed.stdout.decode("utf-8").splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2, 3])
        self.assertIn("Köln", replies[2]["result"]["structuredContent"]["capsule"])


if __name__ == "__main__":
    unittest.main()
