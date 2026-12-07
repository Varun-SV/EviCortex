"""Use EviCortex memory with Google Gemini through the google-genai SDK.

    pip install google-genai
    export GEMINI_API_KEY=...
    python examples/integrations/gemini.py --model <a current Gemini model id> \
        "What did I tell you about the launch date?"

For Gemini CLI, the MCP server (``evicortex mcp``) is simpler; see
docs/integrations.md.
"""

from __future__ import annotations

import argparse
import sys

from evicortex import MemoryToolkit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message", help="what to say to Gemini")
    parser.add_argument("--model", required=True, help="a Gemini model id")
    parser.add_argument("--database", default="evicortex-memory.db")
    parser.add_argument("--namespace", default="assistant/me")
    args = parser.parse_args()

    from google import genai  # imported here so the module compiles without the SDK
    from google.genai import types

    client = genai.Client()
    with MemoryToolkit.open(args.database, namespace=args.namespace) as memory:
        config = types.GenerateContentConfig(
            system_instruction=memory.system_prompt,
            tools=memory.tools("gemini"),
            # This script runs the tool loop itself, so keep the SDK from trying to.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents: list = [
            types.Content(role="user", parts=[types.Part.from_text(text=args.message)])
        ]
        for _ in range(8):  # bound the tool loop
            response = client.models.generate_content(
                model=args.model, contents=contents, config=config
            )
            calls = response.function_calls or []
            if not calls:
                print(response.text)
                return 0
            contents.append(response.candidates[0].content)
            parts = [
                types.Part.from_function_response(
                    name=call.name, response=memory.call(call.name, dict(call.args or {}))
                )
                for call in calls
            ]
            contents.append(types.Content(role="user", parts=parts))
    print("stopped after 8 tool rounds", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
