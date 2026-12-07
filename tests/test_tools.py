from __future__ import annotations

import json
import unittest

from evicortex import EviCortex
from evicortex.tools import (
    READ_ONLY_TOOL_NAMES,
    TOOL_FORMATS,
    TOOL_NAMES,
    MemoryToolkit,
    UnknownToolError,
    anthropic_tools,
    export_tools,
    gemini_tools,
    mcp_tools,
    openai_responses_tools,
    openai_tools,
)


class ToolDefinitionTests(unittest.TestCase):
    def test_every_format_lists_the_same_tools_in_a_stable_order(self) -> None:
        self.assertEqual(
            TOOL_NAMES,
            ("memory_recall", "memory_expand", "memory_remember", "memory_stats"),
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in openai_tools()], list(TOOL_NAMES)
        )
        self.assertEqual(
            [tool["name"] for tool in openai_responses_tools()], list(TOOL_NAMES)
        )
        self.assertEqual([tool["name"] for tool in anthropic_tools()], list(TOOL_NAMES))
        self.assertEqual([tool["name"] for tool in mcp_tools()], list(TOOL_NAMES))
        declarations = gemini_tools()[0]["function_declarations"]
        self.assertEqual([tool["name"] for tool in declarations], list(TOOL_NAMES))

    def test_provider_shapes(self) -> None:
        openai = openai_tools()[0]
        self.assertEqual(openai["type"], "function")
        self.assertEqual(openai["function"]["parameters"]["required"], ["query"])
        responses = openai_responses_tools()[0]
        self.assertEqual(responses["type"], "function")
        self.assertIn("parameters", responses)
        self.assertIn("input_schema", anthropic_tools()[0])
        mcp = mcp_tools()[0]
        self.assertIn("inputSchema", mcp)
        self.assertTrue(mcp["annotations"]["readOnlyHint"])
        self.assertFalse(mcp_tools()[2]["annotations"]["readOnlyHint"])

    def test_gemini_omits_empty_parameter_objects(self) -> None:
        declarations = {
            tool["name"]: tool for tool in gemini_tools()[0]["function_declarations"]
        }
        self.assertNotIn("parameters", declarations["memory_stats"])
        self.assertIn("parameters", declarations["memory_recall"])

    def test_read_only_export_drops_the_write_tool(self) -> None:
        for name in TOOL_FORMATS:
            text = json.dumps(export_tools(name, include_write=False))
            self.assertNotIn('"memory_remember"', text)
        self.assertNotIn("memory_remember", READ_ONLY_TOOL_NAMES)

    def test_exports_are_json_serializable_and_independent_copies(self) -> None:
        for name in TOOL_FORMATS:
            json.dumps(export_tools(name))
        first = openai_tools()
        first[0]["function"]["parameters"]["required"].append("mutated")
        self.assertEqual(openai_tools()[0]["function"]["parameters"]["required"], ["query"])

    def test_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            export_tools("nope")


class MemoryToolkitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = EviCortex.open(":memory:")
        self.addCleanup(self.memory.close)
        self.toolkit = MemoryToolkit(self.memory, namespace="user/alice")

    def test_remember_recall_expand_round_trip(self) -> None:
        saved = self.toolkit.call(
            "memory_remember",
            {
                "content": "Alice switched from coffee to green tea.",
                "source": "chat",
                "claims": [
                    {"subject": "Alice", "predicate": "drinks", "value": "green tea"}
                ],
            },
        )
        self.assertTrue(saved["ok"], saved)
        self.assertEqual(saved["claims"][0]["authority"], "model")

        recalled = self.toolkit.call(
            "memory_recall", json.dumps({"query": "What does Alice drink?"})
        )
        self.assertTrue(recalled["ok"], recalled)
        self.assertIn(saved["memory_id"], recalled["evidence_ids"])
        self.assertIn("green tea", recalled["capsule"])
        self.assertLessEqual(recalled["estimated_tokens"], recalled["budget_tokens"])

        expanded = self.toolkit.call("memory_expand", {"memory_id": saved["memory_id"]})
        self.assertTrue(expanded["ok"])
        self.assertEqual(
            expanded["memory"]["content"], "Alice switched from coffee to green tea."
        )
        self.assertNotIn("namespace", expanded["memory"])

        stats = self.toolkit.call("memory_stats")
        self.assertEqual(stats, {"ok": True, "memories": 1, "claims": 1, "integrity_ok": True})

    def test_namespace_is_fixed_by_the_host(self) -> None:
        other = MemoryToolkit(self.memory, namespace="user/bob")
        saved = other.call("memory_remember", {"content": "Bob's locker code is 4417."})
        result = self.toolkit.call("memory_expand", {"memory_id": saved["memory_id"]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "not_found")
        recalled = self.toolkit.call("memory_recall", {"query": "locker code"})
        self.assertEqual(recalled["evidence_ids"], [])
        rejected = self.toolkit.call(
            "memory_recall", {"query": "locker", "namespace": "user/bob"}
        )
        self.assertEqual(rejected["error"]["code"], "invalid_arguments")

    def test_argument_errors_are_returned_not_raised(self) -> None:
        cases = [
            ("memory_recall", {}),
            ("memory_recall", {"query": "  "}),
            ("memory_recall", {"query": "x", "budget_tokens": 10**6}),
            ("memory_recall", {"query": "x", "budget_tokens": True}),
            ("memory_recall", "{not json"),
            ("memory_recall", "[1, 2]"),
            ("memory_remember", {"content": ""}),
            ("memory_remember", {"content": "x", "claims": [{"subject": "a"}]}),
            ("memory_remember", {"content": "x", "claims": "nope"}),
            ("memory_remember", {"content": "x", "occurred_at": "not a date"}),
        ]
        for name, arguments in cases:
            with self.subTest(name=name, arguments=arguments):
                result = self.toolkit.call(name, arguments)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"]["code"], "invalid_arguments")
        self.assertEqual(self.memory.stats("user/alice").memories, 0)

    def test_unknown_tool(self) -> None:
        with self.assertRaises(UnknownToolError):
            self.toolkit.call("drop_tables", {})
        payload = json.loads(self.toolkit.call_json("drop_tables", {}))
        self.assertEqual(payload["error"]["code"], "unknown_tool")

    def test_read_only_toolkit_refuses_writes(self) -> None:
        reader = MemoryToolkit(self.memory, namespace="user/alice", allow_write=False)
        self.assertEqual(reader.tool_names, READ_ONLY_TOOL_NAMES)
        self.assertNotIn("memory_remember", reader.system_prompt)
        with self.assertRaises(UnknownToolError):
            reader.call("memory_remember", {"content": "x"})
        names = [tool["name"] for tool in reader.tools("anthropic")]
        self.assertNotIn("memory_remember", names)

    def test_open_owns_and_closes_the_memory(self) -> None:
        with MemoryToolkit.open(":memory:", namespace="n") as toolkit:
            self.assertTrue(toolkit.call("memory_stats")["ok"])
        with self.assertRaises(Exception):
            toolkit.memory.stats()

    def test_rejects_blank_namespace(self) -> None:
        with self.assertRaises(ValueError):
            MemoryToolkit(self.memory, namespace=" ")


if __name__ == "__main__":
    unittest.main()
