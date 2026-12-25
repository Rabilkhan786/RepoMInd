# AI Coding Agent

A local-first, terminal-based AI Coding Agent implemented in **Python 3.12**, independently following the five-layer, 18-component architecture of the original Go-based OpenCode reference.

Uses **one** LangChain `create_agent` root running on **LangGraph**, composing Deep Agents middleware (`FilesystemMiddleware`, `SkillsMiddleware`, `SubAgentMiddleware`, `UnsupportedContentMiddleware`), LangMem (`create_memory_manager`), SQLite (`aiosqlite` + `AsyncSqliteSaver`), Typer, Rich, Pydantic Settings, `lsprotocol`, `watchfiles`, and `httpx`.

No web frontend, HTTP server, full-screen TUI, custom agent loop, or custom checkpoint engine.

## Architecture (5 Layers)

1. **CLI and Application** — `cli.py`, `app.py`, `slash_commands.py`, `config/schema.py`, `config/settings.py`
2. **AI Assistance** — `agent/coder.py`, `agent/prompts.py`, `agent/providers.py`, `agent/middleware.py`
3. **Workspace Intelligence** — `workspace/permissions.py`, `workspace/changes.py`, `workspace/tools/{filesystem,commands,external}.py`, `workspace/lsp/{client,watcher}.py`
4. **Terminal Interface** — `terminal/chat.py`, `terminal/session_switcher.py`
5. **Sessions and Storage** — `storage/{database,sessions,messages,receipts,file_history,memory}.py`

### Storage Layout (Outside Edited Repositories)

Under `~/.coding-agent/data/`:
- `application.sqlite3` — strictly **8 application tables**: `workspaces`, `sessions`, `runs`, `messages`, `tool_executions`, `permission_decisions`, `file_history`, `memories`
- `checkpoints.sqlite3` — owned by LangGraph `AsyncSqliteSaver` (`thread_id == session_id`)

### Fixed 17 Tool Capabilities

`ls`, `glob`, `grep`, `read_file`, `write_file`, `edit_file`, `apply_patch`, `run_command`, `get_diagnostics`, `web_fetch`, `sourcegraph`, `task`, `web_search`, `find_definition`, `find_references`, `write_todos`, `ask_user`

*(MCP tools are reviewed extensions outside this count.)*

## Setup (Windows / Python 3.12 / uv)

```powershell
uv python install 3.12
uv sync
uv run coding-agent --help
```

Start inside a target workspace:

```powershell
uv run coding-agent --workspace D:\path\to\repo --mode ask
uv run coding-agent sessions --workspace D:\path\to\repo
```

Configure API keys via environment variables (never committed or logged): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `TAVILY_API_KEY`, `SOURCEGRAPH_TOKEN`.

Optional global/project TOML configuration lives at `~/.coding-agent/config.toml` and `<workspace>/.coding-agent/config.toml`. Project config **cannot** weaken trusted global security policy or redirect storage.

## Verification Results (Deterministic Suite)

| Command | Exit Code | Result |
| --- | --- | --- |
| `uv lock --check` | `0` | Resolved 111 packages |
| `uv run ruff check .` | `0` | All checks passed |
| `uv run ruff format --check .` | `0` | 54 files already formatted |
| `uv run mypy src` | `0` | Success: no issues found in 32 source files |
| `uv run pytest -q` | `0` | `68 passed, 1 skipped, 1 warning in 15.71s` |
| `uv run coding-agent --help` | `0` | Help rendered cleanly |

- The 1 skipped test is the unprivileged Windows `os.symlink` escape test (`Path.resolve(strict=True)` + `is_relative_to()` containment is enforced and tested with `..` traversal).
- The 1 warning is an upstream deprecation warning inside `trustcall/_base.py` (`Send` import).
- Packaging note: `langmem==0.0.30` imports `orjson` without declaring it, so `orjson` is pinned explicitly in `pyproject.toml`.

## Evaluation Spec

- `evals/cases.jsonl` defines all **42 planned evaluation case specifications** from `Docs/EVALUATION.md`, labeled by `execution_lane` (`deterministic`, `live_model`, `live_integration`).

## Honestly Blocked / Not Yet Verified (Live Release Gates)

All individual **live integration gates now PASS** (Phases 1–12 complete). The only remaining unexecuted item is running the full live-model 42-case reproducible coding benchmark in Phase 13:

1. **Phase 4 — Dual live LLM providers:** **PASS** — `gemini:gemini-3.5-flash-lite` and `groq:openai/gpt-oss-120b` both passed live tool-calling + streaming (`langchain-groq==1.2.1` added; `openai:gpt-4o-mini` returned HTTP 429 no credits).
2. **Phase 8 — Docker isolation runtime:** **PASS** — `run_isolated_docker_command()` verified live on Docker `29.9.3` (`python:3.12-alpine`): execution OK, `:ro` mount blocked writes, `--network none` blocked outbound network.
3. **Phase 9 — Live external LSP servers:** **PASS** — `basedpyright-langserver` (Python) and `typescript-language-server` + `typescript@5` (TypeScript) both returned real diagnostics, definitions, and references (`utf-16`).
4. **Phase 11 — Live external integrations:** **PASS** — Live **Sourcegraph** (2 real matches with repo/revision/path), live **Tavily** (`HTTP 200`, 2 results), live **`web_fetch`** (`HTTP 200`, truncated=True), and live controlled stdio **MCP** (`langchain-mcp-adapters==0.3.2`, `delete_doc` blocked by policy, `lookup_doc` invoked) all **PASS**.
5. **Phase 13 — Evaluation & live benchmarks (Sequence 5):** Automated suite at **126 passed, 1 skipped, 1 warning** (`ruff`, `mypy`, `uv lock --check`, `git diff --check` clean). Live gates verified: Groq & Gemini tool calling/streaming, Python (`basedpyright-langserver`) & TypeScript (`typescript-language-server`) LSP, Tavily `web_search`, DNS-pinned `web_fetch`, Sourcegraph public search, `FastMCP` stdio MCP, and Docker secret-free staging. All 42 planned cases in `evals/cases.jsonl` executed: **41/42 PASS (97.6%)** — 21/21 deterministic and 20/21 live (`CODE-04` hit the 12-call test budget; remaining 10 cases used `in=311,795`, `out=4,924`, `total=316,719` Gemini tokens). Real OSS repo benchmark `pytest-dev/iniconfig@3ea727eafdc7`: functional verification `verify_exit=0` (`IniConfig.has_section()`), run stopped cleanly at `12/12` model calls (`in=201,111`, `out=580`, `total=201,691` tokens).

## Documentation

- [AGENTS.md](AGENTS.md)
- [PLAN.md](PLAN.md)
- [Docs/PRODUCT.md](Docs/PRODUCT.md)
- [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md)
- [Docs/DATABASE_DESIGN.md](Docs/DATABASE_DESIGN.md)
- [Docs/AGENT_DESIGN.md](Docs/AGENT_DESIGN.md)
- [Docs/EVALUATION.md](Docs/EVALUATION.md)