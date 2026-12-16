# Harness design

AUG's interfaces (Telegram, REST, pushes, jobs) talk to one contract, `Harness`, and
never to the thing that runs a turn. Three harnesses implement it: `LangGraphHarness`
(`v13_kimi`, `v13_glm`), `ClaudeCodeHarness` (`v14_claude_code`) and `CodexHarness`
(`v14_codex`), both described below; the `v15_*` versions add the Home Assistant reflex.

## The contract (`aug/core/harness/`)

```python
class Harness(ABC):
    async def run(self, message: Message, context_id: str, turn: TurnContext) -> AsyncIterator[HarnessEvent]
    async def inject_user_message(self, message: Message, context_id: str) -> bool  # False when idle
    async def inject_context(self, text: str, context_id: str, *, author: ContextAuthor) -> None
    async def cancel(self, context_id: str) -> bool                     # ends with TurnEnded(cancelled=True)
    async def compact(self, context_id: str) -> bool                    # caller holds the run lock
    async def oneshot(self, prompt: str, tier: ModelTier = ModelTier.STRONG, *, system: str = "") -> str
    def running(self, on_unsolicited) -> AsyncContextManager             # entered once by the lifespan
```

- `run()` never raises. Its first event is `TurnStarted` (from then on
  `inject_user_message()` reaches the turn), its last is always one `TurnEnded`, carrying `error:
  HarnessError | None`, `cancelled` and `unconsumed` (messages injected too late,
  which the caller runs as a follow-up turn).
- In between come harness events, the only thing interfaces render: `TextDelta`,
  `ToolStarted`, `ToolProgress`, `ToolEnded`, `FileEmitted`, `StatusUpdate`,
  `ApprovalRequested`, `ApprovalResolved`. Events inside a tool call carry `parent_id`, the id of that
  call's `ToolStarted`; a subagent's tool calls are `ToolStarted` events whose parent
  is the subagent's call. Tool names are canonical (no harness prefix).
- Every harness maps its client's exceptions onto `HarnessError.kind`:
  `context_full`, `rate_limited`, `auth`, `unavailable`, `step_limit`, `internal`.
  What the user is told per kind is `HARNESS_ERROR_MESSAGES` in `prompts.py`.
- `Message` is `TextPart`s and `FilePart`s (files are saved by the interface and passed
  by path, never as bytes; see Files below) plus the `Sender`. `TurnContext.reply_to` says where replies
  go; `attended=False` marks pushes and jobs, where nobody can answer an approval.
- `oneshot()` is a bare model call (no tools, no history) for jobs. The caller asks for
  a tier; each harness maps tiers to its own models (`LangGraphHarness(models=...)`, from
  `_TIER_MODELS` in the registry).
- The base `run()` registers each turn's `AgentRun` (what `/stop` and `inject_user_message()` find)
  and drops it when the turn ends; a harness adds its own bookkeeping in the
  `_open_turn` / `_close_turn` hooks. A turn the agent started by itself
  (`unsolicited`) registers none. Each `AgentRun` names its `owner`, the harness
  that started it: `/stop` and a message typed mid-turn go to that harness, whichever
  agent is selected now, and a harness acts only on its own runs (`_active_run`).
- `inject_context()` (base class only) queues text for a session without running a
  turn (`aug/storage/pending_context.py`): an `inject` push (`author="external"`) and
  what an `agent_isolated` push sent to the chat (`author="agent"`). The base `run()`
  puts the queue, rendered as one `TextPart`, before the message's own parts in the
  message the agent sees (never in the transcript): the newest 20, older ones only
  counted as dropped. Once the turn ends without an error it deletes exactly the rows
  it read; after an error the next turn shows them again. An isolated push holds the
  chat's run lock from the end of its generation until its record is queued, so the
  chat's next turn always sees it.
- The base `run()` logs every turn and tool call and appends it to AUG's own
  transcript (`aug/core/transcript.py`: the conversation's rows of the `events`
  table, `aug/storage/events.py`), the same way on every harness. Files appear in it
  as path, media type, filename, size and sha256, never bytes. The transcript is a
  record; nothing feeds it back to a model. It never costs a turn anything: a record
  is only queued, and one background writer inserts the queue in order (what it can't
  write is logged and dropped); the reflexes' read is given up on after a few seconds,
  whatever the database does, and gives them no history. `/stop` never waits for it.

## Tools: `ToolContext` (`aug/core/harness/tool_context.py`)

Every turn hands its tools a `ToolContext` (LangGraph: in the run config, read with
`current_tool_context()`).

- `ctx.emit(event)` adds a progress or status event to the turn's stream, under the
  tool that emits it.
- `ctx.send_file(stored, caption)` sends the user a file already in the outbox, as a
  `FileEmitted` under the tool. Tool results carry text only.
- `await ctx.request_approval(request)` asks the user and waits inside the tool, so the
  turn never pauses. The interface shows `ApprovalRequested` and answers it with
  `pending_approvals.resolve(id, decision)` (Telegram buttons `ap:{id}:{o|a|d}`, REST
  `POST /chat/{context_id}/approve`). A request answers once: a second tap is "already
  handled". Unattended turns get `NO_USER` at once; a typed message instead of a tap
  is `REPLIED` and joins the turn; no answer in 30 minutes is `TIMED_OUT`; `/stop`
  cancels the wait. Each returns its own "NOT executed" string, and a tool whose
  approval was not granted ends with `ToolEnded(error=True)`.

## Files (`aug/utils/storage.py`, `aug/utils/media.py`)

Every file lives in the workspace, `data/workspace/files/`, which survives `/clear`:
`inbox/YYYY-MM/` for what the user sent, `outbox/YYYY-MM/` for a snapshot of each file
sent to the user, and `index/<id>.json` with its metadata.

- **In.** The interface saves each file to the inbox (`store_file`) and passes a
  `FilePart(path, media_type, filename)`. Images are normalised on the way in: HEIC and
  anything over 1568 px on the long edge become a JPEG at most 1568 px. A voice note
  gets its Whisper transcript as a `TextPart` next to the audio `FilePart`; a location
  becomes a `TextPart`. Telegram groups an album (one update per item, sharing a
  `media_group_id`) into one message, together with any message sent alongside it,
  and takes video, video notes and animations;
  REST resolves `ChatRequest.attachments` (ids from `POST /files/upload`).
- **LangGraph.** Every `FilePart` is rendered with a hint carrying its path
  (`[Image from user: <path>]`, `[File from user: …]`), so the agent can hand it to
  tools. Images are stored in history as `[[img:path|mime]]` markers and every model
  call expands all of them the same way, re-reading each from its path: the image
  itself plus the hint when the model has vision, the hint alone (and
  `describe_image`) when it hasn't. The prompt prefix stays byte-identical turn to
  turn, so it stays cached; stored files are read-only so an image can't change under
  it. Only images in the file store, of a type models accept, are inlined (anything
  else a marker names gets the hint), at most the newest 50 per request, and
  compaction counts each image at about 1.6k tokens.
- **Out.** A file reaches the user only as a `FileEmitted`. `respond_with_file(path,
  caption)` is the tool for any file on disk: it refuses the paths in
  `aug/core/tools/blocked_paths.py` (shared with `run_bash`), snapshots the file into
  the outbox and emits. `generate_image`, `edit_image` and the skills tools emit the
  same way, and so do a subagent's tools. Telegram sends by media type (photo, voice,
  audio, video, animation, else a document, which is also the fallback when Telegram
  refuses the first form); a live chat sends at once, a push after its text. REST
  streams `event: file` with the file's id and url, and `GET /files/{id}/content`
  serves it.

## Who holds which lock (`aug/core/run.py`)

- `run_lock(context_id)`: held for a whole turn by whoever runs one: interfaces
  (including the follow-up turn for unconsumed messages), `/compact` and
  `fire_push`. Two turns never share a context.
- `routing_lock(context_id)`: short. Serialises "inject into the turn in flight, or
  queue a new one". An interface starts its turn under it and holds it until
  `TurnStarted`, so a message arriving in between is injected, not queued behind.

## Claude Code (`aug/core/harness/claude_code/`)

`ClaudeCodeHarness` runs a `ClaudeCodeProfile` (model, effort, Claude's built-in tools,
AUG's tools, oneshot models) on the Claude Agent SDK. `claude-agent-sdk` is pinned, and
the CLI comes inside it, so both move together.

- **Processes.** Each chat gets its own CLI process (`ChatSession`), opened on first use
  and kept warm. The evictor closes idle ones after an hour (the prompt cache's
  lifetime) and keeps at most 8 idle; a process with a turn in flight or background
  work running is never closed. A closed session resumes from Claude's own session file
  on the next message.
- **Records.** `/app/data/claude/aug-sessions/` keeps one record per `context_id`: the
  Claude session id, the address, and the prompt and skills the session started with
  (`RecordStore`, `aug/core/harness/records.py`, shared with any harness that runs an
  agent CLI).
  A resumed session gets them back unchanged, so `/prompt` and the cache hold across
  restarts. `CLAUDE_CONFIG_DIR` is `/app/data/claude`, so Claude's session files survive
  a redeploy.
- **Setup changes.** Each process is fingerprinted (prompt, skills, model, effort,
  tools, CLI settings). When the fingerprint changes (an MCP server added, say), the
  next turn restarts the process and resumes.
- **Prompt.** Claude Code's own prompt plus AUG's session prompt (`append`), without
  the skills index. `setting_sources=[]`: nothing loads from `~/.claude` or the
  workspace's `.claude/`. The workspace loads as a local plugin named `aug`, and the
  session's skills are passed explicitly (`aug:<name>`), which also hides the CLI's own
  bundled skills.
- **Tools.** AUG's tools (the MCP manager's included) reach Claude through two
  in-process MCP servers: `aug_core` with the profile's `always_loaded` tools, which
  are in every request (`alwaysLoad`), and `aug` with the rest, which Claude looks up
  through ToolSearch when it needs them. Each call runs the LangChain tool with the
  turn's `ToolContext` (`invoke_tool`, `aug/core/harness/tool_bridge.py`), so tools
  don't know which harness runs them. Events use canonical names (the
  `mcp__aug_core__` / `mcp__aug__` prefix stripped), so moving a tool between the two
  changes nothing outside Claude's own session. Claude's own
  tools are an allowlist (`_CLAUDE_BUILTIN_TOOLS`) and run without approval
  (`permission_mode="dontAsk"`): anything not listed, including a tool a new CLI adds,
  is refused. Approvals stay on AUG's tools that ask for them.
- **Guard.** A PreToolUse hook (`claude_code/guard.py`) refuses the blocked paths
  (`blocked_paths`) in Bash, Read, Write, Edit, NotebookEdit, Glob and Grep, and
  rewrites every shell command to run through hushed, as `run_bash` does. The CLI
  starts through `cli.sh`, which keeps only the allowlisted environment variables
  (`_ENV_KEEP`): AUG's own secrets never reach it.
- **Login.** A one-year `claude setup-token` token, the `CLAUDE_CODE_OAUTH_TOKEN`
  secret in hushed. It never refreshes, so it can't die on a failed refresh, and any
  number of processes share it. `/claude_login` in Telegram renews it
  (`aug/core/harness/claude_code/login.py`): AUG runs `setup-token` in a pseudo-terminal
  (`aug/utils/claude_setup_token.py`), sends the sign-in link as a button, and takes
  the code the sign-in page shows from the next message, which is deleted at once and
  never reaches the agent. When the login was issued is kept in the database
  (`service_state` `claude_login`), read only for the `/claude_login` status line (a
  failed read shows no known date). A completed `/claude_login` calls
  `login_renewed()` on every Claude Code harness the registry has built
  (`registry.claude_code_harnesses()`): each keeps a login generation in memory, part
  of the fingerprint, so each process restarts with the new token at its next turn
  (never mid-turn, and not while background work runs); a turn never reads the
  database for it. An expired or revoked login is the `login` error kind, whose message names
  `/claude_login`.
- **Turns.** One reader per process maps the SDK's messages onto harness events. A
  turn ends at its result followed by the CLI going idle, so a message injected late
  still belongs to it. When background work finishes after the turn, the CLI starts a
  turn by itself; it is delivered through `running(on_unsolicited)` to
  `dispatch.deliver_unsolicited`, which sends it like an agent push under the chat's
  run lock. `/stop` ends any turn in flight, one no run owns (a self-started turn, a
  `/compact`) included; a `/compact` that takes over 10 minutes is stopped, and the
  user is told either way. Claude's cron is off: scheduling stays with `create_task`
  and `set_reminder`.
- **Errors.** Assistant errors, rate-limit events and error results map onto
  `HarnessError` kinds (`authentication_failed` and 401/403 are `login`); a rejected rate limit carries its reset time, and a warning
  becomes a status line.
- **`oneshot()`** is a bare query from a neutral folder: no tools, no settings, one turn.

Tests: `tests/test_claude_code.py` scripts the SDK's messages; `tests/test_claude_code_cli.py`
runs the real CLI against a fake Messages API (`tests/claude_fake_api.py`), free.

## Codex (`aug/core/harness/codex/`)

`CodexHarness` runs a `CodexProfile` (model, effort, AUG's tools, oneshot models) on
Codex, signed in with ChatGPT. `openai-codex-cli-bin` (the Codex binary) is pinned; AUG
talks to its `app-server` over JSON-RPC itself (`aug/utils/codex_app_server.py`), so a
tool call that waits half an hour for an approval holds nothing else up.

- **One process.** Every Codex profile shares one app-server (`CodexRuntime`), because
  the ChatGPT login refreshes by rotating its refresh token: two processes refreshing at
  once would sign each other out. The registry makes the one runtime and passes it to
  every `CodexHarness` it builds (it outlives `configure_harnesses()` and profile
  rebuilds); `/codex_login` takes it from `registry.codex_shared_runtime()`. It starts on first use; if it dies, or leaves a
  request unanswered past its deadline (it is stuck, and is stopped), the next use
  starts it again and threads resume. Each chat is a Codex thread on it; idle threads
  past `MAX_OPEN_THREADS` are unloaded, and resume on their next message.
- **Records.** `/app/data/codex/aug-threads/` keeps one record per `context_id`
  (`RecordStore`, as on Claude Code): the thread id, the address, the prompt the thread
  started with, and the last context usage seen. `CODEX_HOME` is `/app/data/codex`, so
  Codex's own thread files survive a redeploy, and a thread resumes with its prompt
  unchanged.
- **Prompt.** Codex's own prompt plus AUG's session prompt as developer instructions,
  without the skills index. Nothing loads from `~/.codex`, and the workspace's AGENTS.md
  is not read again as a project doc (it is in AUG's prompt). The workspace's skills are
  Codex skills (an extra skills root); Codex's bundled ones are off.
- **Tools.** AUG's tools (the MCP manager's included) are dynamic tools: the profile's
  `always_loaded` ones plainly, the rest deferred in the `aug` namespace until Codex
  looks them up. Codex asks AUG to run each call (`item/tool/call`); `invoke_tool` runs
  it with the turn's `ToolContext`, as on Claude Code. AUG's tools are the same set as
  Claude Code's: `web_fetch` reads pages, since Codex has no fetch tool of its own. A
  thread keeps the tools it started with (Codex stores them with it): tools added later,
  an MCP server installed say, reach a chat's next session; a call to a tool since
  removed answers that it is gone. Codex's own memory, goals, apps, plugins and image
  generation are off; its shell, patch, web search, image viewing and subagents stay,
  without approval and without a sandbox (AUG's container is the boundary, as on Claude
  Code).
- **Guard.** Codex runs `aug/core/harness/codex/guard.py` (as a file, so a shell command
  doesn't wait for the whole harness package to import) before its shell, patch and
  image tools; shell commands from Codex's code mode reach it too. It refuses the
  blocked paths (`blocked_paths`, which include all of `CODEX_HOME`: the login, the hook
  config, every chat's thread), resolving a patch's and an image's relative paths
  against the call's directory, and rewrites every shell command to run through hushed.
  `write_stdin` reaches no hook, but only writes to a process that started through the
  guard. Codex lets a call through when its hook crashes, prints what it can't read or
  times out, so the guard fails closed by itself: a call of a shape it doesn't know is
  refused, it gives up before Codex's time limit, and it runs behind a shell line that
  turns any failure into exit 2, which Codex takes as a refusal. Codex only runs a hook
  from `CODEX_HOME/config.toml` once it is trusted: AUG writes that file at each start
  and trusts its own hook, and only it, then checks the trust took. Config files Codex
  would rank above AUG's settings (`managed_config.toml`, `requirements.toml`) are
  removed at each start. The app-server's environment keeps only `_ENV_KEEP` (AUG's own
  secrets never reach it); commands also lose `CODEX_HOME`, and run in a plain shell,
  since a login shell would reset `PATH` and lose AUG's venv.
- **Login.** `/codex_login` in a private Telegram chat (its code signs AUG in to whoever
  enters it first): a ChatGPT sign-in by device code. AUG sends the sign-in link as a
  button and a short code; the user enters the code on the sign-in page, and the message
  turns into "Codex is signed in as …". Nothing is pasted back into the chat. Codex
  keeps the login and refreshes it; the runtime also refreshes it once a day, so it
  never lapses for lack of use. A turn on a signed-out Codex, or a rejected login, is
  the `login` error kind, whose message names `/codex_login`. `/cancel` ends a sign-in
  in progress, Claude's or Codex's.
- **Turns.** A turn is ours from the moment AUG asks for it (`thread.py`) and ends at
  its `turn/completed`. `inject_user_message()` is `turn/steer` (a message steered in before the turn
  could take it, and refused, comes back as `unconsumed`); `cancel()` is
  `turn/interrupt`, which also cancels the AUG tool running. A stop that lands before
  Codex has named the turn is sent once it does, and a stopped turn ends within ten
  seconds even if Codex never says so; whatever Codex says later about a turn ended that
  way is ignored. A turn also ends, as `unavailable`, once Codex has said nothing for
  `SILENT_SECONDS` with no tool call or subagent running, and one whose reader stops
  early is interrupted. `/stop` reaches a compaction or a turn Codex started by itself
  too, and a compaction stops after `COMPACT_SECONDS`. What Codex says about a turn is
  matched to it by its `turnId`: the late word of a turn ended here never reaches the
  next, and a tool call for a stopped or ended turn never runs. Subagents run on
  multi-agent v2 whatever the model's metadata says (v1 lets a thread drive any thread
  whose id it knows), and a chat never takes over a thread another chat listens to. A
  subagent runs on a thread of its own; each of its turns shows as one `subagent` call
  with its work filed under it. A turn Codex starts by itself (a subagent's answer
  arriving after its turn ended) is delivered like Claude's, through
  `running(on_unsolicited)`.
- **Errors.** `TurnError.codexErrorInfo` maps onto `HarnessError` kinds (`unauthorized`
  and HTTP 401/403 are `login`); a used-up plan window is `rate_limited` with its reset
  time. `/status` shows the plan's five-hour and weekly windows.
- **`oneshot()`** is an ephemeral, read-only thread with Codex's tools and extra context
  off and the caller's system prompt as its base instructions; it is unloaded once
  answered, and interrupted if it takes too long.

Tests: `tests/test_codex.py` scripts Codex's notifications; `tests/test_codex_cli.py`
runs the real app-server against a fake Responses API (`tests/codex_fake_api.py`), free;
`tests/test_codex_login.py` covers the sign-in.

## Names

`context_id` is a chat's current session (Telegram's `/clear` starts a new one);
`conversation_id` is the stable chat it belongs to. LangGraph's checkpoint key and
the Postgres columns keep the old name `thread_id`.

## Jobs (`aug/core/jobs.py`)

A job is an async function that receives a harness. `JOBS` is the one list of what runs
when (UTC crontab) and on which profile, so each job runs once whichever agent versions
are live:

```python
JOBS = [
    JobSpec(job="dream_light", cron="0 3 * * *", profile="v13_kimi"),
]
```

`job_runner` schedules them at startup and, in the background, runs any job whose
scheduled time passed since its last run (`service_state` `job:<name>`). `/consolidate` calls
`job_runner.run()`; one run of a job at a time. Scheduled tasks
and reminders are not jobs: they belong to a chat and run on its profile through
`fire_push`.
