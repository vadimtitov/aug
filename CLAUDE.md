# CLAUDE.md — AUG Development Guide

## What is AUG?

**AUG** — Agent Using Graph. Personal AI assistant backend:
- FastAPI + LangGraph 1.0 state machines
- All LLM calls routed through a LiteLLM proxy
- Frontends: Telegram bot, REST API (web/iOS)

---

## Project structure

```
aug/
├── aug/
│   ├── app.py                  ← FastAPI factory + lifespan (DB pool, checkpointer, Telegram)
│   ├── config.py               ← Settings via pydantic-settings; get_settings() is lazy + cached
│   ├── core/
│   │   ├── llm.py              ← build_chat_model() factory — always ChatOpenAI → LiteLLM proxy
│   │   ├── state.py            ← AgentState + AgentStateUpdate (Pydantic models)
│   │   ├── prompts.py          ← Every LLM-facing string; build_session_prompt() assembles a session's system prompt
│   │   ├── workspace.py        ← Workspace layout + startup migration; session_prompt() reads it into a prompt
│   │   ├── workspace_template/ ← AGENTS.md a fresh install starts with
│   │   ├── memory.py           ← Memory file init, append_note(), nightly consolidation (the dream)
│   │   ├── jobs.py             ← Background jobs: JOBS (which job, when, on which profile) + job_runner
│   │   ├── registry.py         ← Profiles (v13_kimi, v13_glm, v14_claude_code, v14_codex…) + get_harness() and the one shared CodexRuntime; moves chats off deleted versions
│   │   ├── harness/            ← Harness ABC + types (Message, TurnContext, TurnEnded…), ToolContext,
│   │   │                          records.py (agent CLI session records), tool_bridge.py (AUG tools for agent CLIs)
│   │   │   ├── langgraph/      ← LangGraphHarness + LangGraph stream-event translation
│   │   │   ├── claude_code/    ← ClaudeCodeHarness: SDK session reader, MCP bridge, guard, CLI wrapper, login
│   │   │   └── codex/          ← CodexHarness: shared app-server runtime, thread events, dynamic tools, guard hook, login
│   │   ├── run.py              ← run_registry: per-context run lock, routing lock, LangGraph AgentRuns
│   │   ├── dispatch.py         ← fire_task / fire_push / broadcast — pushes run through the harness
│   │   ├── transcript.py       ← AUG's own append-only turn log (the `events` table); never fails a turn
│   │   ├── chat_search/        ← Past chats from `events`: ChatSearch protocol, in-memory BM25 index
│   │   │                          (tantivy, rebuilt at startup), read_conversation() paging from the DB
│   │   ├── mcp/                ← MCP servers: manager (sessions → tools), install plans, restart flow
│   │   ├── agents/
│   │   │   ├── base_agent.py   ← BaseAgent ABC with agentic loop in build()
│   │   │   ├── chat_agent.py   ← ChatAgent, TimeAwareChatAgent, AugAgent
│   │   │   └── fake_agent.py   ← Hardcoded response, no LLM (for testing)
│   │   └── tools/
│   │       ├── brave_search.py ← Web search via Brave API
│   │       ├── fetch_page.py   ← Returns web pages' text (markdown), up to 12k chars a page
│   │       ├── web_fetch.py    ← WebFetch's contract: url + prompt → a small model's answer
│   │       ├── run_bash.py     ← Shell access with secret injection + blocklist
│   │       ├── note.py         ← Mid-conversation memory capture
│   │       ├── chats.py        ← search_chats / read_chat: the agent's other chats
│   │       └── memory.py       ← Legacy key-value memory tools (remember/recall/forget)
│   ├── api/
│   │   ├── security.py         ← require_api_key FastAPI dependency
│   │   ├── schemas/            ← Pydantic request/response models
│   │   ├── routers/            ← FastAPI routers (chat, threads, files, hooks)
│   │   └── interfaces/         ← BaseInterface + Telegram + REST: receive, build a Message, render events
│   ├── storage/                ← The database: schema.py (every AUG table), Database (engine, migrate()),
│   │   │                          migrations/ (Alembic, numbered 0001…), one module per data area
│   │   │                          (tasks.py, oauth.py, conversations.py, events.py, locations.py,
│   │   │                          service_state.py, pending_context.py) — see "Storage" below
│   ├── dev/scripted.py         ← dev-only "scripted" agent for the scenario suite (SCRIPTED_AGENT)
│   └── utils/
│       ├── storage.py          ← File storage abstraction
│       ├── logging.py          ← JSON (prod) / human-readable (dev) structured logging
│       ├── data.py             ← DATA_DIR, WORKSPACE_DIR and the paths inside it, read_data_file() / write_data_file()
│       ├── homeassistant.py    ← HomeAssistantClient: typed HA REST+WebSocket client with entity cache
│       ├── stealth_browser.py  ← StealthBrowserClient: the stealth-browser sidecar's HTTP API
│       ├── codex_app_server.py ← CodexAppServer: JSON-RPC client for `codex app-server`
│       ├── fetching/           ← Fetching web pages for fetch_page and web_fetch
│       │   ├── fetcher.py      ← tiers (curl_cffi, then the stealth browser), domain memory, redirects
│       │   └── page_content.py ← page classification (ok/blocked/thin) + markdown extraction
│       └── user_settings.py    ← per-user settings; get_setting() / set_setting() with nested path
├── tests/
├── docs/
│   ├── backlog/                ← TODO, tool ideas, tech debt, production hardening
│   ├── design/                 ← Design docs (memory, skills, webhook)
│   ├── setup-guides/           ← Setup guides (gmail, portainer, browser)
│   └── prd/                    ← PRDs
├── Makefile
├── pyproject.toml
├── Dockerfile
├── stealth-browser/            ← sidecar: Camoufox behind POST /fetch, for aug/utils/fetching
├── docker-compose.yml          ← local dev: aug + postgres
└── docker-compose.prod.yml     ← production: aug only
```

---

## Running locally

```bash
cp .env.example .env   # fill in required values
make run               # docker compose up --build — logs stream to terminal, Ctrl+C stops
```

---

## Testing the agent via API

Local API key is set in `.env` as `API_KEY`.

**Single invoke:**
```bash
curl -s -X POST http://localhost:8000/chat/invoke \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"message": "what time is it?", "context_id": "test-1", "agent": "default"}' \
  | python3 -m json.tool
```

**Streaming (SSE):**
```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"message": "search the web for latest AI news", "context_id": "test-2", "agent": "default"}'
```

**Health check:**
```bash
curl http://localhost:8000/health
```

`context_id` names the chat's current session (`/clear` starts a new one);
`conversation_id` is the stable chat it belongs to. The REST API has no `thread_id`
alias; only `/hooks/push` still accepts `thread_id`, for existing automations.

---

## Scenario suite (free end-to-end check)

```bash
make scenarios                 # writes .scenarios/transcript-<commit>.txt
make scenarios ONLY=s3,s4      # a subset
```

Runs AUG against a fake LLM and a fake Telegram (`scripts/fakes.py`) through the
dev-only `scripted` agent, drives S1–S8 (reply, tool progress, approvals, injection,
/stop, /compact + /clear, errors, pushes) and writes what a user would see. Its own
compose project and ports (8013, 8091), no `.env`, so it never calls a real model or
bot. Run it on `main` and on your branch and `diff` the transcripts to prove "no
behaviour change". Scripts and step formats: top of `scripts/fakes.py`.

---

## Adding a new agent

1. Create `aug/core/agents/<name>_agent.py` subclassing `BaseAgent` or `ChatAgent`, or
   reuse `AugAgent`.
2. Register it in `aug/core/registry.py`: a profile that takes MCP tools goes in
   `_build_profiles()`, next to `v13_kimi` and `v13_glm`; its `oneshot()` models per tier go
   in `_TIER_MODELS`.

```python
# aug/core/registry.py, _build_profiles()
"v13_kimi": AugAgent(
    model=_KIMI,
    tools=[*_TOOLS, *_MCP_MANAGEMENT_TOOLS, make_run_subagent_tool(...), *mcp_tools],
    temperature=0.0,
    recursion_limit=100,
    compaction_model=_KIMI,
    ...
),
```

A Claude Code profile is a `ClaudeCodeProfile` in `_build_profiles()` instead: its
model and effort, Claude's built-in tools it may use (an allowlist), AUG's tools, which
of them Claude keeps loaded (`always_loaded`; the rest wait behind its ToolSearch), and
its `oneshot()` models per tier (see `docs/design/harness-design.md`). A Codex profile
is a `CodexProfile`: model and effort, AUG's tools, which of them Codex keeps loaded
(the rest wait in its `aug` namespace), and its `oneshot()` models per tier.

A new Claude Code version becomes the default: point `NEW_CONVERSATION_PROFILE` at it.
New chats and the background jobs (the dreams) run on that profile.

A deleted version needs no cleanup: at startup `migrate_conversations()` moves every
chat set to it onto `v13_kimi` (`v13_glm` for a glm version).

`ChatAgent` accepts: `model`, `system_prompt`, `tools`, `temperature`, `max_tokens`,
`max_retries`, `timeout`, `seed`.

### Hooks (override in subclass)
- `preprocess(state)` — runs before LLM; builds the session prompt on a session's first turn, annotates messages, etc.
- `respond(state)` — **required**; calls the LLM.
- `postprocess(state)` — runs after LLM; logging, filtering, etc.

All return `AgentStateUpdate(messages=[...])` or `AgentStateUpdate(session_prompt="...")`. Fields of `AgentState` that a node may leave unset must default to `None`: LangGraph writes back every non-`None` field a node returns.

---

## Adding a new tool

1. Create `aug/core/tools/<name>.py` with a `@tool`-decorated function.
2. Add it to the relevant agent in `registry.py`.

```python
from langchain_core.tools import tool

@tool
def my_tool(query: str) -> str:
    """Description the LLM uses to decide when to call this tool."""
    ...
```

### Tool implementation standard

The user does not have time to manually test every tool. **You are expected to test it yourself** before considering a tool done. The service is running locally, the API key is in `API_KEY` env var, and you know how to call the endpoints. Use them.

**What "done" means for a tool:**

1. **It actually works end-to-end.** Call the streaming endpoint with a real prompt that exercises the tool. Watch the logs. Confirm the tool ran and returned a sensible result — not just that the code looks right.

2. **Failure modes are handled honestly.** When a tool fails, it must return an unambiguous error string. Never return a neutral or success-sounding message when the task didn't complete — the main agent will take it at face value and lie to the user. If `final_result` is None, if a subprocess failed, if an API returned an error — say so explicitly. A good failure string directly tells the agent what to report: `"Task did NOT complete. Errors: ..."`.

3. **The return value is informative.** The tool's return value is what the main LLM reads. Vague strings like `"Task completed."` or `"Done."` cause hallucination. Be specific about what was done, what was found, or what failed.

4. **Third-party library APIs are verified.** Don't assume the library's API matches its documentation or your prior knowledge. Read the installed source (`site-packages`) to confirm method signatures, parameter names, and return types before using them. Libraries change.

5. **Unit tests cover the real behaviour.** Tests must mock at the right boundary. If a function does DNS resolution, mock the DNS call. If a return value changed shape (e.g. resolved hostname in URL), update the assertion. Tests that pass by accident are worse than no tests.

6. **Corner cases are tested:**
   - Tool not configured (missing env var, missing API key) → graceful message
   - External service fails or times out → clean error, no crash
   - Empty / None return from underlying library → handled explicitly
   - Ambiguous success (task ran but produced no result) → treated as failure, not success

---

## Storage

All AUG tables live in one database behind `aug/storage` (design:
`docs/design/storage.md`). AUG migrates it to the newest schema at boot, before
anything uses it; a failed migration stops the boot.

**Adding or changing a table:**

1. Declare it in `aug/storage/schema.py` as an ORM class on `Base` (singular name,
   docstring saying what it holds): `Mapped[X]` is NOT NULL, `Mapped[X | None]`
   nullable, `mapped_column(...)` only for keys, `unique` and server defaults; indexes
   and composite keys in `__table_args__`.
2. `make migration m="add conversations"` — autogenerates the next numbered file in
   `aug/storage/migrations/versions/` against `DATABASE_URL` (the dev compose exposes
   postgres on localhost:5432), after bringing that database to the newest migration.
3. Review the generated file: it is a draft. Existing installs must survive it
   (inspect before create, data steps idempotent), and its `downgrade()` must undo it
   (only the baseline `0001` has no downgrade). Autogenerate does not see a changed
   partial-index predicate (`postgresql_where` / `sqlite_where`): write that by hand,
   drop the index and create it again with the new predicate (the schema test catches
   a predicate the migrations don't match).
4. Commit it with the `schema.py` change. `tests/test_storage.py` fails if the two
   disagree.

Rules:
- Every AUG table is declared in `schema.py`, nowhere else.
- Rows are read and written through `Database.session()` (`expire_on_commit=False`):
  one short-lived session per operation, never shared between concurrent tasks. No
  relationships or lazy loading. Rows are modified only inside `aug/storage`.
- Every schema change is a migration — never `CREATE`/`ALTER` from application code.
- No SQL and no database driver outside `aug/storage`. Each data area has a module
  there (`tasks.py`, `oauth.py`, `conversations.py`, `events.py`, `locations.py`,
  `service_state.py`, `pending_context.py`) of plain async functions, one short transaction each, that
  return frozen dataclasses, never ORM rows; callers import the
  module (`from aug.storage import tasks` → `await tasks.get(task_id)`). They run on
  PostgreSQL and SQLite alike: "now" is computed in Python with
  `timestamps.now(session)` (it takes the session's connection first, so a wait for
  the pool never makes it stale), datetimes go in and come out as aware UTC.
- Every table in the database is AUG's except `FOREIGN_TABLES` in
  `aug/storage/database.py` (LangGraph's checkpoint tables, `alembic_version`), which
  Alembic never touches. Removing a table from `schema.py` generates its drop; a new
  non-AUG table in the same database goes into `FOREIGN_TABLES` first.
- Alembic is configured in code (`aug/storage/database.py`), not `alembic.ini`; AUG applies
  migrations at boot; new ones are written with `make migration` (`scripts/make_migration.py`).
- PostgreSQL tests: `@pytest.mark.postgres`, skipped unless `TEST_POSTGRES_URL` is set
  (see `tests/test_storage_postgres.py`).

---

## User settings

User-facing settings live in `/app/data/settings.json` and are a Pydantic model in
`aug/utils/file_settings.py`. Read with `load_settings()`, write with `save_settings()`.
(Runtime state written by the app itself — job timestamps, MCP operations, shared
locations — lives in the database instead: `aug/storage/service_state.py`,
`aug/storage/locations.py`.)

```python
from aug.utils.file_settings import load_settings, update_settings

model = load_settings().tools.browser.model
async with update_settings() as s:
    s.tools.bash.blacklist.append("rm -rf /")
```

### Per-conversation settings

Anything a user picks *for the place they are talking in* is a column of the
`conversations` table (`aug/storage/conversations.py`), one row per conversation ID:
today the agent version (`NULL`: no selection), Telegram's /clear counter and the
live-location throttle (`aug/storage/locations.py`); the table also records the
conversation's title on its platform (a Telegram topic's name), which
`BaseInterface.conversation_info()` returns with its link and whether it is direct. It is not in `settings.json` (migration `0002` imported the old `conversations` block from there).

Rules:
- The conversation ID comes from `BaseInterface.conversation_id(context_id)` — every
  interface implements it and must prefix its own namespace (`tg-`, `rest-`) so keys
  from different frontends never collide.
- A conversation ID must be **stable across context resets**. Telegram context IDs carry
  a session counter that /clear bumps; `conversation_id` strips it so the selection
  survives.
- Each Telegram forum topic is its own conversation — settings must never leak between
  topics in the same group.
- Read/write agent selection through `await BaseInterface.get_agent_version(context_id)` /
  `await set_agent_version(context_id, agent)` — never call `conversations.get()` /
  `set_agent()` for it directly, so the inheritance fallback below applies everywhere.
- A conversation with no selection of its own inherits from
  `BaseInterface.parent_conversation_id()` (Telegram: a topic falls back to its group).
  A conversation with neither selection runs on `NEW_CONVERSATION_PROFILE`
  (`aug/core/registry.py`).

---

## Configuration philosophy

Making behaviour configurable via `settings.json` is good — but only when we are
confident a setting will be used and won't need to change shape later. Once something
is in `settings.json`, it is part of the interface: users may set it, scripts may
depend on it, and migrating or removing it has a cost.

Before adding a new setting, ask: is this actually going to be changed, or is it
just a hardcoded value with extra steps? Default to hardcoding. Promote to config
only when there is a clear, immediate reason.

### Environment variables vs `settings.json`

Once a value is configurable, this decides where it goes:

- **Environment variables** (`aug/config.py`) describe the *deployment*: how this
  container is wired into its host. Whoever deploys sets them; they are read at start,
  a change needs a restart, and neither the user nor the agent edits them at runtime.
  Examples: URLs of sibling services (`BROWSER_CDP_URL`, `DATABASE_URL`,
  `LLM_BASE_URL`), the public `BASE_URL`, bootstrap credentials the app needs before
  it can read anything else (`API_KEY`, `TELEGRAM_BOT_TOKEN`), container identity,
  debug and dev switches.
  Test: the same user moving AUG to another host would change it.
- **`settings.json`** (`aug/utils/file_settings.py`) describes *behaviour*: choices the
  user, or the agent on their behalf, makes about how AUG works. It lives in the data
  volume and is editable at runtime. Examples: LLM model choice, MCP servers, SSH
  targets, tool options. Secrets never go in it as plaintext: use `hushed:` references.
  A choice made per conversation (its agent version) is a column of the
  `conversations` table instead (see "Per-conversation settings" above).
  Test: two users on identical hosts might want it different.

LLM model selection is behaviour: when a model becomes configurable, it goes in
`settings.json`, never in an environment variable. Until then, hardcode it.

## Key rules

- **Nothing user-specific** — AUG is a product anyone can install. Code must work for every user out of the box: any language, locale, platform, setup. One user's case (their language, chats, ids, services, names, units) goes into their `settings.json`, never into code defaults, hardcoded logic, tests or comments; when a value must be configurable, its default is sensible for a stranger. User-facing strings are English, in `prompts.py`. Tests use made-up ids.
- **Platform-neutral core** — `aug/core` speaks of conversations, spaces and direct chats. Platform words (topic, forum, group, chat id formats) stay inside the interface that owns them (`aug/api/interfaces/<platform>/`); core never parses platform ids.
- **Minimal diffs** — a pull request does one agreed thing. No drive-by refactors, renames or new abstractions beyond its scope; a bug found on the way is reported, not fixed in passing.
- **Public repository** — code, tests, comments, commit messages and PR descriptions carry the technical problem and fix only: no hostnames, IPs, emails, account or chat ids, or details about the people who run AUG.
- **Version** — every pull request to `main` raises `__version__` in `aug/__init__.py` (the only place it is set; `pyproject.toml` reads it). Semver: MAJOR for breaking changes, MINOR for features, PATCH for fixes. CI's `version` job fails a PR that doesn't. After bumping it, reinstall the package (`uv sync --reinstall-package aug`) or the version test still sees the old one.
- **LLM access** — always via `build_chat_model()` in `aug/core/llm.py`. Never instantiate `ChatOpenAI` directly.
- **Settings** — always via `get_settings()` from `aug/config.py`. Never import `settings` at module level.
- **Prompts** — all hardcoded strings passed to an LLM (system prompts, tool instructions, consolidation prompts, format instructions) must be defined as named constants in `aug/core/prompts.py`. Never define prompt strings inline in other modules.
- **No behaviour prompts in code** — a prompt belongs in code only if it describes how the harness, an interface or a tool works, i.e. it is true for anyone running AUG (formatting rules, error and approval messages, tool docstrings, environment facts). Who the agent is (persona, voice) goes in the workspace's `AGENTS.md`, which the user owns; a fresh install starts from `aug/core/workspace_template/AGENTS.md`. Keep prompts neutral: describe the agent and how things work, never push a working style ("use tools liberally", "always verify", "default to noting"). Recent models follow such lines too literally and loop on tools.
- **Prompt caching** — every agent must benefit from LLM prompt caching. The system prompt is fixed for the life of a conversation's session: it is built on the session's first turn (`AgentState.session_prompt`) and never rebuilt mid-conversation (e.g. because a tool wrote a note, memory changed or a skill was added). Anything that changes per turn (time, location, interface state) goes into the user message, not the system prompt. Changes to the workspace (`AGENTS.md`, memory, skills) take effect when a new session starts. Caching wins over features: if keeping the prompt cacheable means degrading a feature, confirm with the user first, then keep caching.
- **Async everywhere** — `async def` throughout.
- **ruff only** — no black, flake8, isort.
- **uv only** — no `requirements.txt`.
- **Turns go through the harness** — interfaces, pushes and jobs call `get_harness(version).run()` and render its events; they never touch LangGraph (graph state, `Command`, checkpoints). `run()` never raises: errors arrive as `TurnEnded.error` (a `HarnessError` kind), and their user text lives in `HARNESS_ERROR_MESSAGES` in `prompts.py`.
- **One turn per context at a time** — whoever runs a turn holds `run_registry.run_lock(context_id)` for all of it (interfaces, approval resumes, `/compact`, `fire_push`).
- **Background jobs** — a job is an async function that takes a harness, registered in `_JOB_FUNCTIONS` in `aug/core/jobs.py`; the one `JOBS` list says when it runs and on which profile, so it runs once however many versions are live. Model work goes through `harness.oneshot(prompt, tier)`: ask for a tier (`ModelTier.STRONG` / `FAST`), never a model. Run one by hand with `job_runner.run(name)`.

## Code style

- **All imports at the top of the file** — no inline imports inside functions. Solve circular imports by restructuring modules, not by deferring imports.
- **Private functions at the bottom** — public API first, helpers (`_prefixed`) last.
- **No unnecessary abstractions** — three similar lines beat a premature helper.

## Module and class design

- **A folder's name is a promise about every file in it.** In `tools/`, each file is a
  tool. Never put a helper module next to the things a folder is named for: a tool that
  needs its own helpers becomes a package (`tools/<name>/` with `__init__.py`,
  `tool.py` and the helpers), and code shared by several tools goes where its layer
  belongs, not loose in `tools/` (`fetch_page` and `web_fetch` share `utils/fetching/`).

- **Separate concerns by layer.** Client code (how to talk to an API) belongs in `utils/`. Orchestration code (what to do with the data) belongs in `core/`. When both live in the same file, neither is clean. See `aug/utils/homeassistant.py` + `aug/core/reflexes/homeassistant.py` as the canonical example.

- **State belongs to objects, not modules.** If you find yourself writing `_thing: SomeType`, `_thing_at: float`, and `_thing_lock: asyncio.Lock | None` at module level — stop. Those are instance variables. Create a class.

- **Use types everywhere.** Named dataclasses (`@dataclass(frozen=True)`) instead of raw `dict`. Typed method signatures. Makes code self-documenting and lets the type checker catch mistakes.

- **The public interface should read like English.** `client.get_entities(label="aug")` is obvious. Ten private helpers with interleaved global state are not. If you have to explain what a function does, the abstraction is wrong.

- **Ask "what layer does this belong to?" before writing.** Every function should have an obvious home. If you're hesitating, the module boundary is probably wrong.

- **The smell test:** if you see scattered `_foo`, `_foo_at`, `_foo_lock` globals — that's a missing class. If you see client logic mixed with orchestration logic in one file — that's a missing module split.

---

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `API_KEY` | Yes | Shared secret for `X-API-Key` auth |
| `LLM_API_KEY` | Yes | Passed to OpenAI client (dummy string if LiteLLM handles auth) |
| `LLM_BASE_URL` | Yes | LiteLLM proxy URL, e.g. `http://litellm:4000` |
| `DATABASE_URL` | Yes | `postgresql+asyncpg://user:pass@host:5432/dbname` |
| `TELEGRAM_BOT_TOKEN` | No | Bot disabled if absent |
| `TELEGRAM_ALLOWED_CHAT_IDS` | No | Comma-separated user IDs allowed to use the bot and the mini app. If unset, nobody is: the bot answers each message with the sender's ID to put here |
| `BRAVE_API_KEY` | No | Web search tool disabled if absent |
| `PORTAINER_URL` | No | Portainer instance URL, e.g. `http://portainer:9000` |
| `PORTAINER_API_TOKEN` | No | Portainer API token (generate in Portainer → Account Settings) |
| `STEALTH_BROWSER_URL` | No | stealth-browser sidecar, `http://stealth-browser:8100` (compose sets it). Unset: page fetching makes plain requests only |
| `STARTUP_ANNOUNCEMENT` | No | `true` (default) → announce every boot on each interface with a push channel. Set `false` in local dev (`docker-compose.yml` already does) so `--reload` doesn't spam Telegram. |
| `BASE_URL` | For OAuth | Public origin for OAuth links and redirect URIs. Must be `https://` when `DEBUG=false` — the app refuses to boot otherwise. |
| `OAUTH_ENCRYPTION_KEY` | For OAuth | 32 bytes base64 (`openssl rand -base64 32`). Encrypts stored tokens. Keep it durable — losing it means re-authorizing every provider. |
| `DEBUG` | No | `true` → human-readable logs; `false` (default) → JSON. Does NOT affect auth. |
| `DEV_AUTH_BYPASS` | No | `true` → skip Telegram initData HMAC verification. Local dev only. **Must be `false` in production.** |
