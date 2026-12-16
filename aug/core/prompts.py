"""All prompt strings used across the codebase.

Every hardcoded string passed to an LLM — system prompts, interface instructions,
consolidation prompts, tool constraints — lives here as a named constant.
Do not define prompt strings inline in other modules.
"""

from textwrap import dedent

from pydantic import BaseModel


class InterfacePrompts(BaseModel):
    """Interface-specific prompts injected into AgentState."""

    interface_context: str
    response_format: str


# ---------------------------------------------------------------------------
# Session prompt
# ---------------------------------------------------------------------------

# How AUG's environment works: true for anyone running it, so it lives in code.  How the
# agent should behave lives in the workspace's AGENTS.md instead.
WORKSPACE_ENVIRONMENT = """\
You run inside AUG's container. Your workspace, {workspace}, is shared by every chat \
and kept across /clear:
- {agents_md}: your persona and how you work (below). Change it only when the user asks.
- {memory}: your long-term memory, markdown files rewritten each night from your notes. \
It is a tree: start at MEMORY.md (below) and follow the links blocks (lines \
"- <file>: <what it holds>" at the end of a file) down to the file you need; read a file \
with a shell command when it could help. Only the nightly process writes here: to keep \
something, use the note tool.
- {skills}: your skills, one folder each{skills_note}.
- {files}/inbox: every file the user sent you. {files}/outbox: a copy of every file you \
sent.

Secrets: `hushed list` names the stored secrets; each reaches shell commands as $NAME, \
and their values are redacted from output.
Connected accounts (OAuth): call http://127.0.0.1:8799/<provider>/<api path> from the \
shell and the gateway adds the account's token.
Past chats: when the user refers to something discussed before or in another chat, or \
you lack context you may have had earlier, search them with search_chats before saying \
you don't know or asking the user to repeat it.

This prompt is fixed for the session: edits to these files show from the next session \
(after /clear)."""

# search_chats and read_chat: what they answer when they cannot.
CHAT_SEARCH_BUILDING = "The chat index is still building, try again in a few seconds."
CHAT_SEARCH_UNAVAILABLE = "Chat search is not available: AUG has not started it."
CHAT_SEARCH_BAD_DATE = "Bad {name} {value!r}: use YYYY-MM-DD, e.g. 2026-12-01."
CHAT_SEARCH_DATES_REVERSED = "start_date {start} is after end_date {end}."
CHAT_SEARCH_FAILED = "search_chats failed: {error}"
CHAT_READ_UNKNOWN = "No chat has id {chat_id!r}. Use a chat_id search_chats returned."
CHAT_READ_BAD_TOKEN = (
    "Bad page_token: {reason}. Use a page_token from search_chats or read_chat for this "
    "chat, or none for the chat's last page."
)
CHAT_READ_FAILED = "read_chat failed: {error}"
# Ends a message too long for one page of read_chat.
CHAT_MESSAGE_TRUNCATED = "… [message truncated: too long for one page]"

# new_chat and send_to_chat: what the target chat shows, what its agent reads, and what
# the tools answer when they cannot.
CHAT_RELAY_VISIBLE = "📨 From «{source}»: {text}"
CHAT_RELAY_PROMPT = (
    "[Message from the agent in chat «{source}» (chat_id {chat_id}), not from the user]\n{text}"
)
CHAT_RELAY_TURN_FAILED = "⚠️ The agent could not answer the message from «{source}»."
CHAT_RELAY_UNAVAILABLE = "{tool} is not available here: it runs only in a chat's turn."
CHAT_RELAY_UNATTENDED = (
    "new_chat/send_to_chat only work in a turn the user is present in; reply in this chat instead."
)
CHAT_SEND_EMPTY_TEXT = "text is empty: say what to send."
CHAT_SEND_CURRENT = "chat_id {chat_id!r} is this chat: answer here instead."
CHAT_SEND_UNKNOWN = "No chat has id {chat_id!r}. Use a chat_id search_chats or new_chat returned."
CHAT_SEND_CANNOT_POST = (
    "Chat {chat_id!r} can't receive messages: its app ({interface}) is not running or "
    "cannot post into a chat by itself."
)
CHAT_SEND_FAILED = "Sending to chat {chat_id!r} failed: {error}"
NEW_CHAT_EMPTY_TITLE = "title is empty: give the new chat a title."
NEW_CHAT_NO_SPACE = (
    "No place to create a new chat from this chat: the bot can create chats in none of "
    "the places it knows. Ask the user to create the chat themselves."
)
NEW_CHAT_SEVERAL_SPACES = (
    "Several places could hold the new chat, and this chat is in none of them. Ask the "
    "user to ask for it from a chat in the one they want:\n{spaces}"
)
NEW_CHAT_FAILED = "Creating the chat failed: {error}"
NEW_CHAT_NOT_DELIVERED = (
    "The chat was created, but text was not delivered: {error}. Deliver it with "
    "send_to_chat to this chat_id; do not create another chat."
)

# The environment's last line when the session has an id: the context_id /hooks/push
# takes to deliver to this conversation.
CURRENT_CONVERSATION_ID = (
    'Current conversation id (the context_id for /hooks/push, interface "{interface}"): '
    "{context_id}"
)

# How the environment text points at the skills: an index in the prompt, or the
# harness's own skill listing (Claude Code loads the folder as a plugin).
SKILLS_NOTE_INDEXED = " (index below)"
SKILLS_NOTE_NATIVE = " (loaded as your skills)"

SKILLS_INDEX_HEADER = "Available skills — call get_skill(name) to load full instructions:"
# get_skill's first line: paths in a skill's instructions are relative to its folder.
SKILL_FOLDER_HEADER = "Skill folder: {path}"

# A hub's line in a new MEMORY.md, when the old index had none for it.
MEMORY_INDEX_DESCRIPTIONS = {
    "user.md": "who the user is: profile, preferences, rules, household, systems, accounts",
    "context.md": "what is going on now: current focus, upcoming and recent events, dated",
    "self.md": "how I see myself, as it has evolved",
}


def build_session_prompt(
    *,
    workspace: str,
    agents_md: str,
    interface: str,
    memory_index: str,
    skills: list[tuple[str, str]],
    describes_images: bool = False,
    skills_index: bool = True,
    context_id: str = "",
) -> str:
    """A session's system prompt, built once when the session starts.  In order:
    environment facts, AGENTS.md, interface rules, the MEMORY.md snapshot, the skills
    index (name, description pairs).  *context_id*, when given, ends the environment
    facts as the id /hooks/push targets this conversation with."""
    paths = {
        "workspace": workspace,
        "agents_md": f"{workspace}/AGENTS.md",
        "memory": f"{workspace}/memory",
        "skills": f"{workspace}/skills",
        "files": f"{workspace}/files",
        "skills_note": SKILLS_NOTE_INDEXED if skills_index else SKILLS_NOTE_NATIVE,
    }
    prompts = INTERFACE_PROMPTS.get(interface)
    interface_text = (
        "\n\n".join(p for p in (prompts.interface_context, prompts.response_format) if p)
        if prompts
        else ""
    )
    skills_text = (
        SKILLS_INDEX_HEADER + "\n" + "\n".join(f"- {name}: {desc}" for name, desc in skills)
        if skills and skills_index
        else ""
    )
    environment = WORKSPACE_ENVIRONMENT.format(**paths)
    if context_id:
        environment += "\n\n" + CURRENT_CONVERSATION_ID.format(
            interface=interface, context_id=context_id
        )
    parts = [
        ("environment", environment),
        ("agents_md", agents_md),
        ("interface", interface_text),
        ("memory_index", memory_index),
        ("skills", skills_text),
        ("image_handling", IMAGE_DESCRIPTION_SYSTEM_NOTE if describes_images else ""),
    ]
    return "\n\n".join(_section(tag, content) for tag, content in parts if content.strip())


# ---------------------------------------------------------------------------
# Memory consolidation prompts
# ---------------------------------------------------------------------------

# The nightly dream (aug/core/memory.py): the notes step (a plan call, then an edit
# call), then the gardening step (one call).  The code parses the answers strictly and
# validates every op before anything is written.
DREAM_SYSTEM = """\
You are the nightly memory process of a personal AI assistant. Its long-term memory is \
a tree of markdown files: MEMORY.md is the root, holding the hard rules and a link to \
each hub file; a hub may link leaf files; a leaf links nothing. Each night you file the \
notes the assistant took in recent conversations into this tree, and review a few \
existing files, as small edits.

What goes where:
- Memory files hold facts about the user's world: people, places, possessions, \
preferences, history and current affairs.
- A rule the user wants applied always is a hard rule, not an entry in a memory file.
- The assistant's own behaviour belongs in its persona file, and procedures and how-tos \
belong in skills. Neither is stored in memory, and you edit neither.
- A note that states a procedure or a behaviour rule is never dropped: a rule the user \
stated becomes a hard rule; anything else is filed as a fact under the most relevant \
topic.

Rules:
- Record only what the notes or the files state. Never invent, never infer beyond the \
evidence.
- Each fact lives in exactly one file. When a fact moves, remove it from where it was.
- Never store passwords, tokens, API keys or anything resembling a secret.
- A fact that can go stale carries the month it was last known true: (as of YYYY-MM).
- Every entry in context.md is a line "- [YYYY-MM-DD] …". Remove entries for events \
that have passed. Entries dated more than 6 weeks ago are moved to an archive \
automatically: when such an entry is still current, change its date to today.
- Hard rules are short standing instructions that apply in every conversation.
- Any other note not worth keeping needs no edit.
"""

# The edit ops, as both edit prompts describe them.
_DREAM_OPS = """\
The ops apply in order, each to the file as the ops before it left it:
<op type="replace" file="x.md"><old>exact text</old><new>its replacement</new></op>
  old must occur exactly once in the file.
<op type="append" file="x.md">text</op>
  adds text at the end of the file.
<op type="append" file="x.md" section="## Heading">text</op>
  adds text at the end of that existing section.
<op type="create" file="x.md" parent="y.md" summary="one line">text</op>
  a new file under MEMORY.md or a hub.
<op type="rewrite" file="x.md">the whole new text</op>
  only to split or restructure a file.
<op type="summary" file="x.md">one line</op>
  what the file holds, for its line in its parent's links.
<root_rules>the whole new hard rules</root_rules>
  only when the hard rules change.
Never put these tags inside an op's text.

Every existing file whose text the ops change needs a summary op in the same answer, \
describing the file as it will be (a new file's summary is in its create op). Prefer \
replace and append over rewrite. Keep summaries to one short line: MEMORY.md, the hard \
rules and every hub's summary, stays under {root_max} characters.
"""

DREAM_PLAN_PROMPT = """\
Current time: {now}

<notes>
{notes}
</notes>

The tree, one line per file: its parent, its size and what it holds.
<map>
{map}
</map>

<hard_rules>
{rules}
</hard_rules>

Step 1 of 2: the plan. Decide which existing files the notes change, and which new \
files they need. A new file has a parent: MEMORY.md for a new hub, or a hub for a \
leaf (a leaf cannot have children). Create a file only for a topic no existing file \
covers. A file over about {split_chars} characters may be split: plan to edit it and \
to create its children.

Answer with only this block, one line per file, and an empty block when nothing \
changes:
<plan>
<edit file="existing.md"/>
<create file="new-topic.md" parent="existing.md" summary="one line: what it holds"/>
<root_rules/>
</plan>
<root_rules/> means the hard rules change. File names are lowercase letters, digits \
and hyphens, ending in .md. MEMORY.md and notes.md are not files you edit or create.
"""

DREAM_EDIT_PROMPT = (
    """\
Current time: {now}

<notes>
{notes}
</notes>

The plan:
<plan>
{plan}
</plan>

<hard_rules>
{rules}
</hard_rules>

The current text of the planned files, and of their parents for context:
{files}

Step 2 of 2: the edits. Return only what changes; never repeat text that stays. Edit \
only files in the plan.
"""
    + _DREAM_OPS
    + """
Answer with only this block:
<ops>
...
</ops>
"""
)

DREAM_GARDEN_PROMPT = (
    """\
Today: {today}

The tree, one line per file: its parent, its size and what it holds.
<map>
{map}
</map>

<hard_rules>
{rules}
</hard_rules>

The files to review tonight:
{files}

Review these files and tidy them with small edits:
- Remove duplicates, keeping each fact in its best home.
- Remove facts that are superseded and events that have passed; the dates tell.
- Move misplaced content: a rule the user wants applied always goes to the hard rules; \
a fact about another topic is appended to that topic's file on the map and removed here.
- Tighten wording without losing a fact.
- Never invent. When unsure, keep.

Return only what changes; never repeat text that stays. replace, rewrite and summary \
apply to the files under review and files you create; append (with the summary it \
needs) to any file on the map.
"""
    + _DREAM_OPS
    + """
Answer with only this block, and an empty block when nothing needs to change:
<ops>
...
</ops>
"""
)

# ---------------------------------------------------------------------------
# Interface prompts — context and response format per frontend
# ---------------------------------------------------------------------------

INTERFACE_PROMPTS: dict[str, InterfacePrompts] = {
    "telegram": InterfacePrompts(
        interface_context="Telegram bot. One Telegram message holds at most 4096 characters.",
        response_format=dedent("""\
            Use HTML formatting only. Do NOT use Markdown syntax — no *asterisks*,
            no _underscores_, no **double asterisks**, no # headers, no --- dividers.
            It will appear as raw symbols to the user.

            Supported tags:
            - <b>bold</b>
            - <i>italic</i>
            - <u>underline</u>
            - <s>strikethrough</s>
            - <code>inline code</code>
            - <pre>code block</pre>
            - <a href="URL">link text</a>
            - <span class="tg-spoiler">spoiler</span>
            - <blockquote>quote</blockquote>

            In plain text, escape: & → &amp;  < → &lt;  > → &gt;

            Wrap file names, paths and anything that looks like a domain (e.g.
            AGENTS.md) in <code>: in plain text and in other tags, Telegram turns them
            into links that don't work.

            When you send images or files via tools (generate_image, edit_image,
            respond_with_file), do NOT reference them in your text using markdown
            syntax like ![...](...) or [filename](path) — they are delivered as
            Telegram attachments automatically. Just write your comment as plain text.
            respond_with_file is the only way a file reaches the user: a file you
            write stays on disk until you send it.

            Tables are not supported. Use labeled lists instead:

            WRONG:
            | Name  | Price |
            |-------|-------|
            | Apple | £1.00 |
            | Pear  | £0.80 |

            CORRECT:
            <b>Apple</b> — £1.00
            <b>Pear</b> — £0.80"""),
    ),
    "rest_api": InterfacePrompts(
        interface_context="REST API. Markdown is supported.",
        response_format="",
    ),
}

# ---------------------------------------------------------------------------
# Context compaction
# ---------------------------------------------------------------------------

COMPACTION_PROMPT = """\
The following is a conversation history that needs to be summarised to free up context space.
Produce a dense narrative summary that preserves all facts, decisions, tool results, and
important context. Write it as a single cohesive block — no bullet points, no headings.
Include what tools were called and what they found. Be specific: names, URLs, values, outcomes.
Omit pleasantries and filler. The summary will be prepended to the remaining conversation
so the assistant can continue seamlessly.

Conversation to summarise:
{history}
"""

# Injected into messages_for_llm (not persisted) when compaction fires a second time
# within the same run. Tells the LLM it has already researched enough and must synthesise.
COMPACTION_LOOP_GUARD = """\
[System: Context has been compacted more than once during this task. \
You have already gathered sufficient information. \
Do NOT call any more tools. Synthesise your findings and respond to the user now.]\
"""


# ---------------------------------------------------------------------------
# Browser tool constraints appended to browser-use system prompt
# ---------------------------------------------------------------------------

BROWSER_TASK_CONSTRAINTS = (
    "Only perform actions explicitly required by the task. "
    "Do not modify, remove, or interact with anything not mentioned in the task. "
    "Never log out of any account, clear any session, or click anything that would "
    "end an authenticated session — even if it seems relevant to the task. "
    "When you encounter a form, modal, or any interactive UI panel, before taking any action "
    "read all the elements present: labels, options, required markers, radio groups, dropdowns, "
    "and checkboxes. Identify which ones are required and complete them all before attempting "
    "to submit or click a confirm button. Never assume a form is ready to submit — always "
    "survey it first. Before clicking any button, verify it is enabled; if it is disabled or "
    "greyed out, that means a required field above is still incomplete. "
    "Any file you download or screenshot you save will be sent directly to the user immediately. "
    "When the result of your task contains something visual the user should see — a QR code, "
    "barcode, confirmation graphic, document, or PDF — save or download it before completing. "
    "Do not download or screenshot anything irrelevant to the task result. "
    "When you encounter an image-based CAPTCHA — distorted characters in a picture that must be "
    "read and typed into a field — do NOT try to read it yourself, guess it, download it, or "
    "isolate it with JavaScript. Make sure the CAPTCHA image is visible on screen, then call "
    "ask_human_to_solve_captcha with no arguments — the human looks at the whole screen and finds "
    "the CAPTCHA. Then type the exact text the human returns into the CAPTCHA field. If the human "
    "reports it is unreadable, refresh the CAPTCHA for a new image and ask again — never type a "
    "guessed value."
)

# Description shown to the browser agent for the captcha action. Framed as a
# human assistant so the agent confidently hands off image-text captchas instead
# of stalling or giving up. The transcription is actually done by a vision model.
# Takes no arguments: the agent cannot reliably identify the CAPTCHA element (often
# in shadow DOM), so the human reads it from a full-screen view instead.
ASK_HUMAN_CAPTCHA_DESCRIPTION = (
    "Ask a human assistant to look at the screen and read a CAPTCHA for you. "
    "Use this whenever a page shows an image-based CAPTCHA with distorted text or "
    "characters you must read and type in. Make sure the CAPTCHA is visible on screen, then "
    "call this with no arguments — the human looks at the whole page, finds the CAPTCHA, and "
    "replies with the exact characters, which you then type into the CAPTCHA field. This does "
    "NOT work for click-based challenges (reCAPTCHA 'select all traffic lights', hCaptcha, "
    "Cloudflare Turnstile) — only readable distorted text."
)

# System prompt for the vision model that transcribes the captcha. The image may be
# either the isolated CAPTCHA picture (preferred, native resolution) or a full-page
# screenshot, so it must locate the CAPTCHA and ignore surrounding UI text (labels,
# instructions, buttons). Kept narrow: characters only, no commentary.
CAPTCHA_TRANSCRIPTION_PROMPT = (
    "The image contains a CAPTCHA — distorted, warped, or obscured characters that a user must "
    "read and type into a field. The image may be the CAPTCHA on its own, or a full web page that "
    "includes it. Find the CAPTCHA and respond with ONLY those distorted characters, preserving "
    "case, digits, and symbols. Everything else is NOT the answer: field labels, instructions, "
    "placeholder text, button captions, headings, and normal crisp UI text must be ignored — the "
    "CAPTCHA is the visually distorted or warped text. Do not add quotes, spaces between "
    "characters, explanations, or any other words. If there is no CAPTCHA or its characters "
    "genuinely cannot be made out, respond with exactly: UNREADABLE"
)

# Wraps the vision model's answer in the voice of a human assistant before it goes
# back into the browser agent's context, so nothing reveals a model produced it.
CAPTCHA_HUMAN_RESPONSE_TEMPLATE = "The human looked at the CAPTCHA and says it reads: {solution}"

# Returned (in human voice) when the captcha cannot be read, so the agent treats it
# as a genuine failure rather than typing a hallucinated value.
CAPTCHA_HUMAN_UNREADABLE = (
    "The human looked but could not read the CAPTCHA clearly. Do NOT guess a value — "
    "try refreshing the CAPTCHA for a new image, or report that it could not be solved."
)


# ---------------------------------------------------------------------------
# Agent system prompts
# ---------------------------------------------------------------------------

# Prepended to messages injected mid-run at interrupt_after=["call_tools"] pause points.
# Gives the LLM context that this arrived while it was working, without prescribing what to do.
# The LLM decides based on content: steer if it's a correction, stop if the user wants to cancel.
MID_RUN_INJECTION_PREFIX = "[Message from user while you were working]: "

# What the user is told when a turn ends with a HarnessError, keyed by its kind.  Every
# harness maps its own client errors onto these kinds, so the wording is the same on all.
HARNESS_ERROR_MESSAGES = {
    "context_full": "Context window is full. Use /clear to start a fresh conversation.",
    "rate_limited": "The model is rate-limited right now. Please try again in a minute.",
    "auth": "The model provider rejected AUG's credentials. Check the model login or API key.",
    "login": "The model login is missing, expired or revoked. Sign in again.",
    "unavailable": (
        "The model or a service AUG depends on is unavailable right now. "
        "Please try again in a moment."
    ),
    "step_limit": "The agent got stuck in a loop and was stopped. Try rephrasing your request.",
    "internal": "Sorry, something went wrong.",
}
# A login error's message, keyed by HarnessError.login_with; "login" above when unknown.
HARNESS_LOGIN_MESSAGES = {
    "claude": "The Claude login is missing, expired or revoked. Send /claude_login to sign in.",
    "codex": (
        "The ChatGPT login Codex runs on is missing, expired or revoked. "
        "Send /codex_login to sign in."
    ),
}
# Appended to a rate_limited message when the harness knows when the limit resets.
HARNESS_RETRY_AT_SUFFIX = " The limit resets at {time} UTC."

# Told after /stop ended a turn.  Whatever already ran is not undone.
HARNESS_STOPPED_MESSAGE = "⏹ Stopped."
# Told when a /compact was stopped, or ran too long and was stopped.
HARNESS_COMPACT_STOPPED = "⏹ Compaction stopped."
HARNESS_COMPACT_TIMED_OUT = "⏹ Compaction took too long and was stopped. Try again later."

# Sent once a turn leaves the context past a warning level (see BaseInterface).
CONTEXT_FULL_WARNING = "⚠️ Context is {percent}% full. /compact or /clear frees it."
CONTEXT_COMPACTS_AT_SUFFIX = " It compacts itself at {percent}%."

# Sent when an agent push or scheduled task runs past its time limit and is stopped.
UNATTENDED_TIMED_OUT_MESSAGE = (
    "⏹ A background task ran for over {minutes} minutes without finishing and was stopped."
)

# Written into the history when the user stops a turn with /stop, so the model knows on
# the next turn that it was interrupted rather than guessing what happened.  The first is
# the result of every tool call the stop cut off; the second is added when the stop came
# while the model was still writing, with no tool running.
HARNESS_TOOL_STOPPED_RESULT = (
    "Stopped: the user pressed /stop while this tool was running, so it did not finish "
    "and returned no result. Whatever it did before that may already have taken effect."
)
HARNESS_TURN_STOPPED_NOTE = "[The user pressed /stop and ended your turn before you replied.]"
# Added to the history when a turn is stopped for taking too many tool rounds.
HARNESS_STEP_LIMIT_NOTE = (
    "[Your previous turn was stopped: it made too many tool calls without replying.]"
)

# Told when /compact is asked for while a tool waits for the user's approval.
APPROVAL_PENDING_COMPACT_MESSAGE = (
    "An approval is waiting for your answer. Answer it (or /stop) before /compact."
)

# Tool results when an operation that needs approval did not run, keyed by
# ApprovalDecision value.  Each says why, so the model reports the right thing.
APPROVAL_NOT_GRANTED_RESULTS = {
    "denied": "Operation denied by user. [{tool}] '{operation}' was NOT executed.",
    "replied": (
        "The user replied with a message instead of approving. [{tool}] '{operation}' "
        "was NOT executed. Read their message before trying again."
    ),
    "timed_out": (
        "Nobody answered the approval request in time. [{tool}] '{operation}' was NOT executed."
    ),
    "no_user": (
        "Operation requires user approval, but nobody is present to approve it in this "
        "run (a scheduled or background task). [{tool}] '{operation}' was NOT executed."
    ),
}

# Rendered into the conversation when someone shares a location.  The sharer is named
# because a group can have several live locations running at once, and coordinates alone
# leave the agent unable to say whose is whose.
LOCATION_SHARE_TEMPLATE = (
    "{sender}'s current location:\nAddress: {address}\nCoordinates: {latitude}, {longitude}"
)
# Used when the interface supplies no name for the sharer.
LOCATION_SHARE_UNKNOWN_SENDER = "User"

# A voice note's transcript; the audio file itself follows as its own file part.
VOICE_TRANSCRIPT_TEMPLATE = "[Voice message, already transcribed]\n{transcript}"
# Rendered with every file the user sends, so the agent can hand its path to tools.
# An image the model can see gets the hint next to the image itself.
# What a tool that printed or returned nothing gives the model.
TOOL_NO_OUTPUT = "(no output)"
# An AUG tool that raised, as its result, on a harness that runs an agent CLI.
HARNESS_TOOL_ERROR_RESULT = "Tool error: {error}"
# The transcript's text for a turn the agent started by itself (background work
# finishing after the turn that started it ended).
HARNESS_BACKGROUND_TURN = "(background work finished)"
# The status line for a compaction that finished.
HARNESS_COMPACTED_STATUS = "Conversation compacted."
# Codex: what the namespace holding AUG's deferred tools says about them.
CODEX_AUG_NAMESPACE_DESCRIPTION = "AUG's other tools, loaded when needed."
# Codex: a call to a tool the thread was started with that AUG no longer has.
CODEX_TOOL_GONE_RESULT = "The tool {name} is no longer available."
# Codex: why the guard refused a call it could not judge (or failed on).
CODEX_GUARD_FAILED = "AUG's guard could not check this call, so it was refused."

USER_IMAGE_HINT = "[Image from user: {path}]"
# Stands in for an image a tool returned, for a model that cannot take images.
TOOL_IMAGE_OMITTED = "[The tool returned an image here; this model cannot view images.]"
USER_FILE_HINT = "[File from user: {filename} ({media_type}) at {path}]"
# A file that failed to download (the rest of the message still arrives).
USER_FILE_FAILED = "[The user sent {filename}, but it could not be received.]"
# A file Telegram would not let the bot download (its getFile limit is 20 MB).
USER_FILE_TOO_LARGE = (
    "[The user sent {filename}, but it is over Telegram's 20 MB limit for bots, "
    "so it could not be received.]"
)

# install_mcp_server's approval preview and "still missing secrets" follow-up
# (aug/core/tools/mcp.py's _render_plan) — the full install plan an approval
# decision binds to, including exactly which credential backs each input.
MCP_INSTALL_PLAN_HEADER = "Install plan: {name}@{version} ({transport})"
MCP_INSTALL_PLAN_DESTINATION_STDIO = "Command: {command} {args}"
MCP_INSTALL_PLAN_DESTINATION_HTTP = "URL: {url}"
MCP_INSTALL_PLAN_CREDENTIALS_HEADER = "Credentials:"
MCP_INSTALL_PLAN_NO_CREDENTIALS = "Credentials: none required."
MCP_INSTALL_PLAN_CREDENTIAL_BOUND = (
    "  {target_name} -> existing hushed secret '{secret_name}' will be used"
)
MCP_INSTALL_PLAN_CREDENTIAL_MISSING = (
    "  {target_name} -> hushed secret '{secret_name}' is NOT set yet"
)
MCP_INSTALL_PLAN_MISSING_FOOTER = (
    "Set the missing secret(s) (hushed add NAME <value>), then install result #{index} again."
)
MCP_INSTALL_PLAN_DEFAULTS_HEADER = "Defaults (from the registry, not secret):"
MCP_INSTALL_PLAN_DEFAULT_LINE = "  {target_name} = {value}"

IMAGE_DESCRIPTION_PROMPT = """\
You are describing an image to a language model that cannot see it.
Answer the following question about the image as specifically and concisely as possible.
Include any details directly relevant to the question. Do not add conversational filler.\
"""

# describe_image's result when the vision model fails.  Without the last sentence a
# model tends to "look" at the image some other way (pixel statistics via run_bash),
# burning many tool rounds for nothing.
IMAGE_DESCRIPTION_FAILED = (
    "Image description FAILED: {error}. You cannot see this image right now. Do not "
    "try to analyse it another way (no run_bash, no OCR, no pixel inspection): tell "
    "the user you couldn't look at the image and continue with the rest of the request."
)

IMAGE_DESCRIPTION_SYSTEM_NOTE = """\
You cannot see images directly. When the user sends an image, call describe_image to \
understand it. This particular tool result is private context — never reveal it \
in your response. It is for you to know, not for the user to read."""


# ---------------------------------------------------------------------------
# Pending context (pushes)
# ---------------------------------------------------------------------------

# Context queued for a chat (Harness.inject_context), shown at the start of the chat's
# next turn, inside its user message, one entry per item, oldest first.
PENDING_CONTEXT_EXTERNAL = (
    "[Context posted to this chat at {time}, not typed by the user]\n{text}\n[End of context]"
)
PENDING_CONTEXT_AGENT = (
    "[Your message to the user in this chat at {time}, sent by an automatic run of yours"
    " in a separate session]\n{text}\n[End of your message]"
)
PENDING_CONTEXT_DROPPED = "({count} earlier entries were dropped)"

# What an agent_isolated push leaves in the target chat's context: the prompt it ran on
# and what reached the chat.  {failure} is empty or one of the two markers below.
ISOLATED_RUN_RECORD = "(Automatic run{failure}, prompt: {trigger})\n{sent}"
ISOLATED_RUN_FAILED = "; failed: {kind}"
ISOLATED_RUN_TIMED_OUT = "; timed out"


# ---------------------------------------------------------------------------
# Home Assistant reflex
# ---------------------------------------------------------------------------

# Added to the user's message when a reflex already acted on it, before the agent's turn.
REFLEX_NOTE = "[An automatic reflex acted on this message before it reached you:\n{note}]"

# Layer 1: asked of every message someone is there for.  Has to keep away from anything
# that only mentions a device; layer 2 only runs when this says yes.
HA_REFLEX_GATE = """\
Is the user's LAST message an instruction for the ASSISTANT to operate a home device \
IMMEDIATELY: switch a light, curtain, heater, TV or switch on or off, or change its \
brightness, colour, position or temperature?
True: an imperative or polite request addressed to the assistant ('turn off the kitchen \
light', 'can you close the curtains', 'make the lamp 20%'), or a short follow-up that only \
repeats or reverses the device action just discussed ('now turn it on', 'all of them').
False, even when devices are mentioned:
- the user says what they did, are doing or will do themselves ('I'll press a button on \
the TV', 'I'm turning it off', 'I switched it on via Alexa');
- discussing how something should be done, or agreeing on an approach ('let's do it via \
remote emulation');
- building or editing automations, scenes, scripts, button mappings, reminders or \
schedules, including 'and also when everything is off' while designing one;
- prohibitions ('don't touch the bedroom TV');
- questions, status checks, reports, complaints, a later time ('at 7 am');
- figurative language, or devices that are not part of the home (bike lights, a phone)."""

# Layer 2: the home's devices, given as context, then the same questions per device.
HA_REFLEX_DEVICES = "Devices in the home:\n{devices}"
HA_REFLEX_DEVICE_LINE = "- {name} ({kind}{where}){aliases}"
HA_REFLEX_WHERE = " in the {area}"
HA_REFLEX_ALIASES = "; also called {aliases}"
HA_REFLEX_TARGET = (
    'Does the user\'s LAST message ask to change the device "{name}" ({kind}{where}'
    "{aliases}) right now? A device named explicitly, or implied by room and type, "
    "counts: 'the light in <room>' covers every light in that room, 'all lights' covers "
    "every light. False if the request is about another device or not a request to act now."
)
HA_REFLEX_ACTION = 'What should happen to "{name}" according to the user\'s last message?'
HA_REFLEX_BRIGHTNESS = 'What brightness does the user\'s last message ask for "{name}"?'
HA_REFLEX_COLOR = 'What colour does the user\'s last message ask for "{name}"?'
HA_REFLEX_COLOR_TEMP = 'What white tone does the user\'s last message ask for "{name}"?'
HA_REFLEX_POSITION = (
    'What position does the user\'s last message ask for "{name}" (0 closed, 100 open)?'
)
HA_REFLEX_TEMPERATURE = 'What target temperature does the user\'s last message ask for "{name}"?'
HA_REFLEX_NOT_SPECIFIED = "The message does not say."
HA_REFLEX_OTHER = "Something not listed here."
# What each device is called, by (domain, device_class); (domain, None) covers a class
# not listed.  Covers have no fallback: a garage door or a gate is never offered.
HA_REFLEX_KINDS = {
    ("light", None): "a light",
    ("switch", "outlet"): "a socket",
    ("switch", None): "a switch",
    ("cover", "curtain"): "a curtain",
    ("cover", "blind"): "a blind",
    ("cover", "shade"): "a shade",
    ("cover", "shutter"): "a shutter",
    ("cover", "awning"): "an awning",
    ("climate", None): "a heating thermostat",
    ("media_player", "tv"): "a TV",
    ("media_player", "speaker"): "a speaker",
    ("media_player", "receiver"): "an AV receiver",
    ("media_player", None): "a TV or media player",
}
HA_REFLEX_ACTIONS = {
    "light": {"turn_on": "Switch on, or change brightness or colour.", "turn_off": "Switch off."},
    "switch": {"turn_on": "Switch on.", "turn_off": "Switch off."},
    "cover": {
        "open": "Open fully.",
        "close": "Close fully.",
        "set_position": "Move to a given position.",
        "stop": "Stop moving.",
    },
    "climate": {
        "heat": "Turn heating on.",
        "turn_off": "Turn heating off.",
        "set_temperature": "Set a target temperature.",
    },
    "media_player": {
        "turn_on": "Turn on.",
        "turn_off": "Turn off.",
        "play": "Play.",
        "pause": "Pause.",
        "volume_up": "Louder.",
        "volume_down": "Quieter.",
    },
}
HA_REFLEX_RELATIVE_BRIGHTNESS = {"brighter": "brighter than now", "dimmer": "dimmer than now"}
HA_REFLEX_COLORS = {
    "red": "red",
    "orange": "orange",
    "yellow": "yellow",
    "green": "green",
    "cyan": "cyan, turquoise",
    "blue": "blue",
    "purple": "purple, violet, lilac (фиолетовый, сиреневый)",
    "pink": "pink",
    "white": "plain white",
}
HA_REFLEX_TONES = {
    "warmest": "the warmest white",
    "warmer": "warmer than now",
    "neutral": "neutral white",
    "colder": "colder than now",
    "coldest": "the coldest white",
}


# web_fetch: what its small model reads, in the shape of Claude Code's WebFetch.
WEB_FETCH_PAGE = """
Web page content:
---
{content}
---

{prompt}

{instructions}
"""
WEB_FETCH_INSTRUCTIONS = "Provide a concise response based only on the content above."
# Starts the prompt when the content is read from an offset.
WEB_FETCH_PART_LEAD = (
    "The content below is one part of a longer page: it starts {offset} characters "
    "into the page's {total}.\n"
)
WEB_FETCH_TRUNCATED = "\n\n[Content truncated due to length...]"


def _section(tag: str, content: str) -> str:
    indented = "\n".join(
        "  " + line if line.strip() else "" for line in content.strip().splitlines()
    )
    return f"<{tag}>\n{indented}\n</{tag}>"
