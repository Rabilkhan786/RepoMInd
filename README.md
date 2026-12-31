# AI Coding Agent

A local-first, terminal-based AI Coding Agent implemented in **Python 3.12**, independently following the five-layer, 18-component architecture of the original Go-based OpenCode reference.

Uses **one** LangChain `create_agent` root running on **LangGraph**, composing Deep Agents middleware (`FilesystemMiddleware`, `SkillsMiddleware`, `SubAgentMiddleware`, `UnsupportedContentMiddleware`), LangMem (`create_memory_manager`), SQLite (`aiosqlite` + `AsyncSqliteSaver`), Typer, Rich, Pydantic Settings, `lsprotocol`, `watchfiles`, and `httpx`.

No web frontend, HTTP server, full-screen TUI, custom agent loop, or custom checkpoint engine.

## Architecture (5 Layers)

1. **CLI and Application** — `cli.py`, `app.py`, `slash_commands.py`, `config/schema.py`, `config/settings.py`
2. **AI Assistance** — `agent/coder.py`, `agent/prompts.py`, `agent/providers.py`, `agent/middleware.py`
3. **Workspace Intelligence** — `workspace/permissions.py`, `workspace/changes.py`, `workspace/tools/{filesystem,commands,external,lsp}.py`, `workspace/lsp/{client,watcher}.py`
4. **Terminal Interface** — `terminal/chat.py`, `terminal/session_switcher.py`
5. **Sessions and Storage** — `storage/{database,sessions,messages,receipts,file_history,memory}.py`

### Storage Layout (Outside Edited Repositories)

Under `~/.coding-agent/data/`:
- `application.sqlite3` — strictly **8 application tables**: `workspaces`, `sessions`, `runs`, `messages`, `tool_executions`, `permission_decisions`, `file_history`, `memories`
- `checkpoints.sqlite3` — owned by LangGraph `AsyncSqliteSaver` (`thread_id == session_id`)

### Approved 18 Tool Capabilities

`ls`, `glob`, `grep`, `read_file`, `read_tool_output`, `write_file`, `edit_file`, `apply_patch`, `run_command`, `get_diagnostics`, `web_fetch`, `sourcegraph`, `task`, `web_search`, `find_definition`, `find_references`, `write_todos`, `ask_user`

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

Configure API keys via environment variables (never committed or logged): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `TAVILY_API_KEY`, `SOURCEGRAPH_TOKEN`.

Ollama Cloud uses the explicit `ollama-cloud` provider (endpoint `https://ollama.com/v1`, zero extra dependencies via the existing OpenAI-compatible LangChain integration). Local `ollama` never reads `OLLAMA_API_KEY` automatically:

```powershell
uv run coding-agent --workspace "D:\TestWorkspace" --mode build --model ollama-cloud:glm-5.3-flash
```

Optional global/project TOML configuration lives at `~/.coding-agent/config.toml` and `<workspace>/.coding-agent/config.toml`. Project config **cannot** weaken trusted global security policy or redirect storage.

## Verification Results (Deterministic Suite)

| Command | Exit Code | Result |
| --- | --- | --- |
| `uv lock --check` | `0` | Resolved 119 packages |
| `uv run ruff check .` | `0` | All checks passed |
| `uv run ruff format --check .` | `0` | 57 files already formatted |
| `uv run mypy src` | `0` | Success: no issues found in 33 source files |
| `uv run pytest -q --tb=short` | `0` | `151 passed, 1 skipped, 1 warning` |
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

## Recent Reliability & Efficiency Improvements (Phases 1–6)

- **Phase 1 — Runtime-Aware Environment Discovery:** `get_workspace_info` uses the effective runtime `PermissionsConfig` (matching `run_command`) and reports honest GUI status (`library_present_unverified` vs. `unavailable`).
- **Phase 2 — Automatic Post-Edit LSP Diagnostics:** `write_file`, `edit_file`, and `apply_patch` automatically sync modified files with `LspClientManager` and return bounded inline diagnostics. `LspClient` tracks optional LSP `publishDiagnostics.version` and rejects outdated versioned notifications (verified live against `basedpyright-langserver`).
- **Phase 3 — Initial Workspace Context:** Concise, bounded (~`320–450` chars), symlink-safe environment/project context injected before the first model call with zero extra LLM calls.
- **Phase 4 — Context & Token Optimization:** `DEFAULT_MAX_OUTPUT_CHARS` reduced (`50,000 → 8,000`) with head+tail truncation and rolling-tail stream capture; token-based `SummarizationMiddleware.keep`; `grep_max_count=100`; deduplicated/capped LangMem injection; tightened `run_command` docstring. Measured live savings on `gemini:gemini-3.5-flash-lite`: `CASE1 -4.1%`, `CASE2 -14.4%`, `CASE3 (verbose) -52.1%` (`failed → succeeded/passed`).
- **Phase 5 — Evidence-Based Task Completion:** Discovery commands (`--version`, `git -v`, read-only `git` subcommands; keeping `pytest -v` as a real test run) cannot falsely count as `passed`; pre-interrupt current-run evidence survives session resume; `verification_status` is preserved on waiting/budget-exhausted runs and shown in Build-mode CLI output.
- **Phase 6 — Ollama Cloud Provider & Free-Tier Check:** Explicit `ollama-cloud` provider (`https://ollama.com/v1`, `OLLAMA_API_KEY` in `SecretSettings`, zero new dependencies). Authenticated endpoint & `glm-5.3-flash` availability verified via zero-token `GET /v1/models` (`HTTP 200`, 30 models; live inference unverified under `$0` budget). `openrouter:z-ai/glm-5.3:free` verified `$0` pricing (`prompt=0`, `completion=0`) and `tools=True`, but live benchmarks hit upstream HTTP `429` (`Decart` shared pool `overloaded`). No paid fallback occurred.

## Real-World End-to-End Verification (Language-Independent, `$0` Gemini)

RepoMind itself generated, compiled, tested, and verified all 5 applications in isolated temporary workspaces using the **default** `PermissionsConfig` allowlist (zero manual per-language config, authorized host backend because Docker daemon was stopped):

| Case | Hidden Verify | `run_status` / `verif_status` | Calls (`M`/`T`) | Dynamic Approvals | Total Tokens | Elapsed |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 1. Python CLI Expense Tracker | **PASS** (`pytest=0 add=0 list=0 tot=0 bad=1`) | `succeeded` / `failed` *(negative CLI test exited `1`)* | `19`/`18` | `0` | `174,290` | `88.65s` |
| 2. Node.js REST API (`node:test`) | **PASS** (`node_test=0`, `has_server=True`) | `succeeded` / `passed` | `10`/`9` | `2` | `83,179` | `57.97s` |
| 3. TypeScript Inventory App | **PASS** (`tsc=0`, `ts_files=3`, `node_test=0`) | `failed` (`20/20` cap) / `passed` | `20`/`20` | `3` | `161,894` | `96.22s` |
| 4. Repo Bug Fix (`ini_parser`, base `1`) | **PASS** (`pytest=0 hidden=0`) | `succeeded` / `passed` | `13`/`12` | `0` | `70,159` | `111.52s` |
| 5. Python Tkinter Calculator GUI | **PASS** (`pytest=0 gui_import=0`) | `succeeded` / `passed` | `19`/`18` | `0` | `179,306` | `204.77s` |

All 5 live security checks passed (`project_escalation_blocked`, `unknown_exe_requires_approval`, `shell_denied`, `launcher_denied`, `docker_no_silent_host_fallback`).

## Runtime Execution & Real-Repository Benchmarks (Latest Phases)

- **Batch tool execution (Phase 1):** 4-case Gemini benchmark reduced model calls `27 → 24 (-11.1%)`, total tokens `120,024 → 113,302 (-5.6%)`, and elapsed time `95.71s → 72.39s (-24.4%)`.
- **No-progress detection (Phase 2):** Detects repeated and alternating (`A → B → A → B`) non-progress loops (`DEFAULT_MAX_NO_PROGRESS_STEPS=4`, window `8`); 5/5 live cases passed with `0` false positives.
- **Retrievable tool outputs (Phase 3):** `read_tool_output` serves paginated, secret-redacted `stdout`/`stderr` from SQLite `tool_executions` receipts with `2 MB` per-session retention while preserving audit metadata. Live `emit_big.py` retrieved both `STDOUT_MARKER=ALPHA_948271` and `STDERR_MARKER=OMEGA_516394` in `4` calls after `1` `run_command` (`app.sqlite3` `353,296` B, `ckpt.sqlite3` `3,011,536` B including `-wal`/`-shm`).
- **Background command execution (Phase 4):** `run_command` supports `action="run"|"start"|"status"|"stop"` and `read_tool_output` reads live redacted logs from active session-owned handles (in-memory registry keyed by UUID `receipt_id`, max `3`/session, `300s` watchdog, shielded retryable finalization, cleanup on cancellation, `/mode` leaving `build`, `/clear`, and CLI exit). Stale `running` receipts after hard crashes report `status=uncertain` without signaling host PIDs. Verified live on Python HTTP (`30.41s`, `active_after=0`), Node.js REST (`58.97s`, `active_after=0`), and startup-failure/repair (`19.03s`, `active_after=0`).

### Real Open-Source Repository Benchmarks (`$0.00`, `gemini:gemini-3.5-flash-lite`, trusted host)

| Case | Repository (`parent` → `target`) | Condition | Baseline | Indep / Reg | Calls (`M`/`T`) | Total Tokens | Time | Notes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| **CASE-01** | `pytest-dev/iniconfig` (`2502e28` → `7b9a74c`) | Clean snapshot | `54/54` | **True / True** | `20`/`20` | `338,343` | `116.47s` | Fixed universal-newline bug; stopped at `20/20` budget |
| **CASE-02** | `lukeed/regexparam` (`5290e87` → `422f630`) | Dependency-prepared (`npm install`) | `ok=True` | **True / True** | `20`/`26` | `406,243` | `79.62s` | Optional wildcard `/*?` passed all 4 checks; stopped at `20/20` budget |
| **CASE-03** | `pallets/itsdangerous` (`4dffa19` → `31f46a3`) | Clean snapshot | `ok=True` | **True / True** | `20`/`20` | `177,712` | `73.94s` | Removed deprecated `__getattr__` shim + updated `CHANGES.rst` |
| **CASE-04** | `pytest-dev/iniconfig` (`3ea727e`) | Clean snapshot | `ok=False` (`rc=2`) | Invalid baseline | `16`/`17` | `217,563` | `90.34s` | Baseline pytest collection failed (`rc=2`) |
| **CASE-05** | `pallets/itsdangerous` (`672971d`) | Clean snapshot (`ask`) | `ok=True` | Blocked (`429`) | `1`/`1` | `2,754` | `112.52s` | Gemini free-tier daily quota (`500/day`) |

*(Docker live sync + background verification **PASS** on Docker `29.9.3` / `python:3.12-alpine`: `.env` excluded, `:ro` writes blocked, `--network none` blocked, live redacted `stdout`/`stderr` OK, cross-session isolation OK, controlled stop + natural exit OK, zero orphan containers. `opencode`/`freebuff` are not installed locally; paid providers were skipped under `$0` budget.)*

## Documentation

- [AGENTS.md](AGENTS.md)
- [PLAN.md](PLAN.md)
- [Docs/PRODUCT.md](Docs/PRODUCT.md)
- [Docs/ARCHITECTURE.md](Docs/ARCHITECTURE.md)
- [Docs/DATABASE_DESIGN.md](Docs/DATABASE_DESIGN.md)
- [Docs/AGENT_DESIGN.md](Docs/AGENT_DESIGN.md)
- [Docs/EVALUATION.md](Docs/EVALUATION.md)
