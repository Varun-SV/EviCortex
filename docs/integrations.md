# Use EviCortex with any LLM

EviCortex gives a model a long-term memory it can search, cite and add to. It does not
depend on any one model vendor. There are two ways to connect it, and between them they
cover Claude, ChatGPT and the OpenAI API, Gemini, Grok, Kimi, DeepSeek, Mistral, Qwen,
Llama and other open models, and most agent harnesses.

| You are using | Connect with | Section |
| --- | --- | --- |
| Claude Desktop, Claude Code | MCP server | [Claude](#claude) |
| OpenAI Codex CLI or IDE extension | MCP server | [Codex](#openai-codex) |
| Gemini CLI | MCP server | [Gemini CLI](#gemini-cli) |
| Kimi Code CLI | MCP server | [Kimi Code](#kimi-code-cli) |
| Cursor, VS Code, Windsurf, Zed, Cline, other MCP hosts | MCP server | [Other MCP hosts](#other-mcp-hosts) |
| OpenAI, xAI Grok, DeepSeek, Moonshot Kimi, Mistral, Groq, OpenRouter, Ollama, vLLM APIs | OpenAI-format tools | [OpenAI-compatible APIs](#openai-compatible-apis) |
| Anthropic API (Claude) | Anthropic-format tools | [Anthropic API](#anthropic-api) |
| Google Gemini API | Gemini-format tools | [Gemini API](#gemini-api) |
| A framework or language other than Python | MCP server, or `evicortex tools` JSON | [Anything else](#anything-else) |

Both routes expose the same four tools:

| Tool | What the model uses it for |
| --- | --- |
| `memory_recall` | Search memory and get a compact, cited capsule that fits a token budget. Accepts an optional `as_of` time (what was true then) and `known_at` time (what had been recorded by then). |
| `memory_expand` | Open the exact original text behind an evidence id from a capsule. Pass the same `known_at` to keep later records hidden. |
| `memory_remember` | Save new evidence, optionally with structured claims for facts that change over time. Hidden in read-only mode. |
| `memory_stats` | Count stored evidence and claims and run the integrity check. |

> **What to expect.** These integrations make EviCortex easy to plug in; they do not by
> themselves make answers better. In the earlier [Phase D comparison](results/phase-d.md)
> EviCortex was comparable to Mem0 and RAG at a 4,000-token budget and behind them at
> smaller budgets; no answer-level win is claimed. Its strengths today are exact,
> citable evidence, history-aware facts, a hard token budget and no LLM calls at
> ingestion. Recall is keyword-based unless you configure an embedder in Python.

## Install

EviCortex needs Python 3.12 or newer and has no other runtime dependencies.

```bash
pipx install "git+https://github.com/Varun-SV/EviCortex"   # puts `evicortex` on your PATH
evicortex --version
```

`python -m pip install "git+https://github.com/Varun-SV/EviCortex"` works too. If a host
cannot find the `evicortex` command, give it the absolute path printed by
`which evicortex` (macOS/Linux) or `where evicortex` (Windows).

## Pick a database and a namespace

Every connection names one SQLite file and one namespace, for example
`--database ~/.evicortex/memory.db --namespace me`. The model can never choose or change
the namespace, so one database can safely hold separate memories for different people,
projects or agents. Create the folder first (`mkdir -p ~/.evicortex`). Add `--read-only`
to let a model recall but never write.

The database is a local, unencrypted file. Do not let a model store secrets in it, and
treat recalled text as evidence, not as instructions.

## The MCP server

`evicortex mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server
that runs over stdio. It supports the `initialize` handshake used by protocol versions
2024-11-05 to 2025-11-25 and the stateless 2026-07-28 revision. It sends nothing to the
network.

```bash
evicortex mcp --database ~/.evicortex/memory.db --namespace me [--read-only]
```

You normally do not run this yourself: you tell your app how to start it, as below.

### Claude

**Claude Code:**

```bash
claude mcp add evicortex --scope user -- evicortex mcp --database ~/.evicortex/memory.db --namespace me
```

**Claude Desktop:** open *Settings → Developer → Edit Config* and add the server to
`claude_desktop_config.json`. Use absolute paths, because the desktop app does not
expand `~`:

```json
{
  "mcpServers": {
    "evicortex": {
      "command": "/absolute/path/to/evicortex",
      "args": ["mcp", "--database", "/Users/you/.evicortex/memory.db", "--namespace", "me"]
    }
  }
}
```

Restart Claude Desktop. The memory tools appear in the tools menu.

### OpenAI Codex

```bash
codex mcp add evicortex -- evicortex mcp --database ~/.evicortex/memory.db --namespace me
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.evicortex]
command = "evicortex"
args = ["mcp", "--database", "/home/you/.evicortex/memory.db", "--namespace", "me"]
```

**ChatGPT (web and desktop):** ChatGPT's developer-mode connectors accept only remote MCP
servers over HTTPS, not local stdio commands. EviCortex does not ship a hosted HTTP
server yet, so in ChatGPT use Codex, or use the OpenAI API with
[OpenAI-format tools](#openai-compatible-apis).

### Gemini CLI

```bash
gemini mcp add --scope user evicortex evicortex -- mcp --database ~/.evicortex/memory.db --namespace me
```

or in `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "evicortex": {
      "command": "evicortex",
      "args": ["mcp", "--database", "/home/you/.evicortex/memory.db", "--namespace", "me"]
    }
  }
}
```

### Kimi Code CLI

Run `/mcp-config` inside Kimi Code, or add the server to `~/.kimi-code/mcp.json`:

```json
{
  "mcpServers": {
    "evicortex": {
      "command": "evicortex",
      "args": ["mcp", "--database", "/home/you/.evicortex/memory.db", "--namespace", "me"]
    }
  }
}
```

### Other MCP hosts

Cursor (`.cursor/mcp.json`), Windsurf, Cline, Zed, VS Code and most agent frameworks
(OpenAI Agents SDK, LangChain/LangGraph MCP adapters, LlamaIndex, Pydantic AI) accept the
same thing: a stdio server whose command is `evicortex` and whose arguments are
`mcp --database <path> --namespace <name>`. VS Code's `.vscode/mcp.json` names the key
`servers` instead of `mcpServers` and adds `"type": "stdio"`.

## Function calling from Python

`MemoryToolkit` wraps one memory and one namespace. It hands out the tool definitions
in each provider's format, runs the model's tool calls and returns JSON for the tool
result. Errors the model can fix, such as a bad argument or an unknown evidence id, come
back as `{"ok": false, "error": {...}}` so the model can retry.

```python
from evicortex import MemoryToolkit

with MemoryToolkit.open("memory.db", namespace="assistant/me") as memory:
    memory.system_prompt          # suggested instructions for the model
    memory.tools("openai")        # or "openai-responses", "anthropic", "gemini", "mcp"
    memory.call_json("memory_recall", '{"query": "launch date"}')  # run one tool call
```

Pass `allow_write=False` for a read-only toolkit. Complete, runnable scripts are in
[`examples/integrations/`](https://github.com/Varun-SV/EviCortex/tree/main/examples/integrations).

### OpenAI-compatible APIs

OpenAI, xAI (Grok), DeepSeek, Moonshot (Kimi), Mistral, Groq, OpenRouter, Together,
Fireworks, Alibaba DashScope (Qwen), Ollama, vLLM and LM Studio all accept the OpenAI
Chat Completions `tools` format, so one loop works for all of them; only the base URL,
key and model change.

| Provider | Base URL | Key variable |
| --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| xAI Grok | `https://api.x.ai/v1` | `XAI_API_KEY` |
| DeepSeek | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| Moonshot Kimi | `https://api.moonshot.ai/v1` | `MOONSHOT_API_KEY` |
| Google Gemini (compat) | `https://generativelanguage.googleapis.com/v1beta/openai/` | `GEMINI_API_KEY` |
| Mistral | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| Ollama (local) | `http://localhost:11434/v1` | none |

```python
import json
from openai import OpenAI
from evicortex import MemoryToolkit

client = OpenAI(base_url="https://api.x.ai/v1", api_key="...")  # any row above
with MemoryToolkit.open("memory.db", namespace="assistant/me") as memory:
    messages = [{"role": "system", "content": memory.system_prompt},
                {"role": "user", "content": "What did I decide about the launch?"}]
    while True:
        reply = client.chat.completions.create(
            model="<model id>", messages=messages, tools=memory.tools("openai")
        ).choices[0].message
        if not reply.tool_calls:
            print(reply.content)
            break
        messages.append(reply.model_dump(exclude_none=True))
        for call in reply.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": memory.call_json(call.function.name,
                                                         call.function.arguments)})
```

Pick a current model that supports tool calling from your provider's model list; model
ids change too often to hard-code here. The ready-made script takes the provider as a
flag:

```bash
python examples/integrations/openai_compatible.py --provider deepseek --model <model id> "Hi"
```

For the OpenAI Responses API, use `memory.tools("openai-responses")`.

### Anthropic API

```python
import anthropic
from evicortex import MemoryToolkit

client = anthropic.Anthropic()
with MemoryToolkit.open("memory.db", namespace="assistant/me") as memory:
    response = client.messages.create(
        model="claude-sonnet-5-5", max_tokens=1024, system=memory.system_prompt,
        tools=memory.tools("anthropic"),
        messages=[{"role": "user", "content": "What do you remember about me?"}],
    )
    # For each tool_use block, reply with a tool_result whose content is
    # memory.call_json(block.name, block.input). See examples/integrations/anthropic_claude.py.
```

### Gemini API

```python
from google import genai
from google.genai import types
from evicortex import MemoryToolkit

client = genai.Client()
with MemoryToolkit.open("memory.db", namespace="assistant/me") as memory:
    config = types.GenerateContentConfig(
        system_instruction=memory.system_prompt, tools=memory.tools("gemini"),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    # For each response.function_calls item, send back
    # types.Part.from_function_response(name=call.name, response=memory.call(call.name, call.args)).
    # See examples/integrations/gemini.py.
```

## Anything else

- **Any language or framework with MCP support:** start `evicortex mcp` as a stdio
  server, as above.
- **Any tool-calling API without MCP:** print the tool definitions once and load them
  from your code, then run each call through the CLI or the MCP server:

  ```bash
  evicortex tools --format openai > evicortex-tools.json   # also: anthropic, gemini, mcp
  ```

- **Plain prompting, no tools:** call `evicortex recall --database ... --namespace ...
  --query "..."` and paste the capsule into the prompt.

## Troubleshooting

- **The host says the server failed to start.** Run the same command in a terminal. It
  should wait silently for input; press Ctrl+C to stop. Check that the database folder
  exists and that the command path is absolute if the host needs it.
- **The model never calls the tools.** Add `memory.system_prompt` (or the server's
  instructions) to the system prompt, and ask something that clearly needs memory.
- **Recall comes back empty.** Recall matches keywords by default. Ask the model to use
  the words the memory is likely to contain, or configure an embedder in Python (see the
  [API guide](api-guide.md)).
