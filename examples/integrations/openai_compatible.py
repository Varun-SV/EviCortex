"""Use EviCortex memory with any OpenAI-compatible chat API.

One script covers OpenAI, xAI Grok, DeepSeek, Moonshot Kimi, Google Gemini (its
OpenAI-compatible endpoint), Mistral, Groq, OpenRouter and local Ollama, because they
all accept the OpenAI Chat Completions ``tools`` format.

    pip install openai
    export XAI_API_KEY=...            # or OPENAI_API_KEY, DEEPSEEK_API_KEY, ...
    python examples/integrations/openai_compatible.py --provider xai \
        --model <a current model id from the provider> "What do you remember about me?"

Model ids change often, so the script does not guess one: pass ``--model`` with a
model listed in your provider's console that supports tool calling.
"""

from __future__ import annotations

import argparse
import os
import sys

from evicortex import MemoryToolkit

# provider -> (base URL, API-key environment variable)
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "moonshot": ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", ""),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message", help="what to say to the model")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="openai")
    parser.add_argument("--model", required=True, help="a tool-calling model id")
    parser.add_argument("--base-url", help="override the provider's base URL")
    parser.add_argument("--database", default="evicortex-memory.db")
    parser.add_argument("--namespace", default="assistant/me")
    args = parser.parse_args()

    from openai import OpenAI  # imported here so the module compiles without the SDK

    base_url, key_variable = PROVIDERS[args.provider]
    api_key = os.environ.get(key_variable, "") if key_variable else "ollama"
    if not api_key:
        print(f"set {key_variable} first", file=sys.stderr)
        return 2
    client = OpenAI(base_url=args.base_url or base_url, api_key=api_key)

    with MemoryToolkit.open(args.database, namespace=args.namespace) as memory:
        messages: list[dict] = [
            {"role": "system", "content": memory.system_prompt},
            {"role": "user", "content": args.message},
        ]
        for _ in range(8):  # bound the tool loop
            response = client.chat.completions.create(
                model=args.model, messages=messages, tools=memory.tools("openai")
            )
            reply = response.choices[0].message
            if not reply.tool_calls:
                print(reply.content)
                return 0
            messages.append(reply.model_dump(exclude_none=True))
            for call in reply.tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": memory.call_json(
                            call.function.name, call.function.arguments
                        ),
                    }
                )
    print("stopped after 8 tool rounds", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
