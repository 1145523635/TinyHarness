# TinyHarness

TinyHarness is a lightweight Agent Harness example built with LangGraph. It supports multiple model providers, tool calling, safety confirmation, continuous chat, local sandbox execution, and long-term memory.

## Features

- Continuous chat mode: keep talking at the `Chat:` prompt until you enter `/exit` or `/quit`.
- Tool calling loop: the model can read sandbox files, write sandbox files, inspect file metadata, and run Python scripts.
- Safety guard: file writes, file deletes, and high-risk Python execution require human confirmation.
- Local sandbox: tools operate inside `./sandbox` by default.
- Long-term memory: the session is summarized into `memory.json` when you exit.
- Multi-provider support: Anthropic, OpenAI-compatible APIs, DeepSeek, Kimi, Qwen, GLM, MiniMax, Xiaomi, and custom endpoints.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

For OpenAI-compatible providers such as OpenAI, DeepSeek, Kimi, Qwen, GLM, or MiniMax, also install:

```bash
pip install langchain-openai
```

If you want to use the included virtual environment:

```bash
source harness_env/bin/activate
```

Run:

```bash
python harness.py
```

If your system does not provide a `python` command, use:

```bash
python3 harness.py
```

Or run directly with the included virtual environment:

```bash
harness_env/bin/python harness.py
```

## Configuration

Create or edit `.env` in the project root.

### Anthropic

```bash
PROVIDER=anthropic
ANTHROPIC_API_KEY=your_key
MAIN_MODEL=claude-sonnet-4-20250514
MEMORY_MODEL=claude-haiku-4-5-20251001
MAX_STEPS=10
```

### OpenAI-Compatible API

```bash
PROVIDER=openai
OPENAI_COMPATIBLE_API_KEY=your_key
OPENAI_COMPATIBLE_BASE_URL=https://your-api-endpoint/v1
MAIN_MODEL=your-model-name
MEMORY_MODEL=your-model-name
MAX_STEPS=10
```

Common providers can be selected directly with `PROVIDER`. For example:

```bash
PROVIDER=deepseek
OPENAI_COMPATIBLE_API_KEY=your_key
MAIN_MODEL=deepseek-chat
MEMORY_MODEL=deepseek-chat
```

## Continuous Chat

After startup, TinyHarness enters the `Chat:` prompt:

```text
Chat: Write a Python script that prints Fibonacci numbers up to 100, then run it

[HARNESS] Step 1/10 — Agent thinking...
[HARNESS] Step 2/10 — Agent thinking...
=======================================================
  ASSISTANT
=======================================================
I wrote fib.py and ran it. Output: 1 1 2 3 5 8 13 21 34 55 89
=======================================================
  Steps used this turn: 2/10
=======================================================

Chat: Improve the script from last time
```

Each turn carries the current chat context. A later turn can refer to files, answers, and tool results from earlier turns.

## Commands

| Command | Behavior |
|---|---|
| `/exit` | Exit the chat and save long-term memory if the session contains messages |
| `/quit` | Same as `/exit` |
| `/reset` | Clear the current in-memory chat context without deleting `memory.json` |

## Sandbox

Tools operate inside `./sandbox` by default:

```bash
SANDBOX_DIR=./sandbox
```

You can override it in `.env`:

```bash
SANDBOX_DIR=./my-sandbox
```

Relative paths are resolved from the project root. Current file tools use basename-only access to avoid path traversal outside the sandbox.

## Tool Safety

| Tool | Safety Level | Behavior |
|---|---|---|
| `list_files` | Auto-approved | List sandbox files |
| `read_file` | Auto-approved | Read a sandbox file |
| `get_file_info` | Auto-approved | Show file size and modified time |
| `write_file` | Human confirmation | Confirm before writing a file |
| `delete_file` | Human confirmation | Confirm before deleting a file |
| `run_python` | Keyword check | Confirm when high-risk keywords are detected |

When the model requests a write or delete operation, the terminal shows the pending action and asks for `yes` or `no`.

## Long-Term Memory

When you exit, if the session contains user messages, TinyHarness asks the memory model to summarize the session and writes the result to `memory.json`.

On the next startup, `prompts.py` loads recent memories and injects them into the system prompt so the model can see what happened before.

Entering `/reset` only clears the current `conversation_messages` list. It does not delete `memory.json`.

## Project Structure

| File | Purpose |
|---|---|
| `harness.py` | Main entry point, continuous chat loop, LangGraph nodes, and routing |
| `config.py` | Load `.env`, create model instances, configure the sandbox directory |
| `tools.py` | Define file reading, file writing, file metadata, and Python execution tools |
| `guard.py` | Request human confirmation based on tool type and dangerous keywords |
| `prompts.py` | Build the system prompt and inject long-term memory |
| `memory.py` | Load, save, and summarize long-term memory |
| `memory.json` | Long-term memory storage |
| `sandbox/` | Default tool workspace |

## Development Check

Use the included virtual environment for syntax checks:

```bash
harness_env/bin/python -X pycache_prefix=/private/tmp/tinyharness_pycache -m py_compile config.py tools.py prompts.py memory.py guard.py harness.py
```

If your Python can write bytecode caches normally, you can also run:

```bash
python3 -m py_compile config.py tools.py prompts.py memory.py guard.py harness.py
```

## License

If this project includes a `LICENSE` file, use that file as the source of truth.
