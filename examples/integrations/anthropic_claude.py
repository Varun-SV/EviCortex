"""Use EviCortex memory with Claude through the Anthropic Messages API.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
    python examples/integrations/anthropic_claude.py "Remember that I prefer short answers."

For Claude Desktop, Claude Code or claude.ai, the MCP server (``evicortex mcp``) is
simpler; see docs/integrations.md.
"""

from __future__ import annotations

import argparse
import sys

from evicortex import MemoryToolkit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message", help="what to say to Claude")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--database", default="evicortex-memory.db")
    parser.add_argument("--namespace", default="assistant/me")
    args = parser.parse_args()

    import anthropic  # imported here so the module compiles without the SDK

    client = anthropic.Anthropic()
    with MemoryToolkit.open(args.database, namespace=args.namespace) as memory:
        messages: list[dict] = [{"role": "user", "content": args.message}]
        for _ in range(8):  # bound the tool loop
            response = client.messages.create(
                model=args.model,
                max_tokens=2048,
                system=memory.system_prompt,
                tools=memory.tools("anthropic"),
                messages=messages,
            )
            if response.stop_reason != "tool_use":
                print("".join(b.text for b in response.content if b.type == "text"))
                return 0
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = memory.call_json(block.name, block.input)
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                            "is_error": '"ok":false' in result,
                        }
                    )
            messages.append({"role": "user", "content": results})
    print("stopped after 8 tool rounds", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
