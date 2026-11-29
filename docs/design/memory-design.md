# Memory Design — AUG Personal Assistant

## Goal

Build an AI personal assistant that feels genuinely known over months and years of use.
The agent should know the user deeply, have a stable sense of its own identity, and evolve
as the relationship develops.

The mechanism: plain-text files in `workspace/memory/`, written back periodically by a
background consolidation job (the dream) from mid-conversation notes.

## How memory reaches the agent

The workspace (`/app/data/workspace/`) holds `AGENTS.md` (persona and approach), `memory/`,
`skills/` and `files/`. Each session's system prompt is built once, when the session starts
(`aug.core.workspace.session_prompt`), in this order: environment facts (in code, including
where memory lives), `AGENTS.md`, the interface's rules, a snapshot of `memory/MEMORY.md`,
the skills index. It is stored with the session and reused on every turn, so the cached
prompt prefix never changes mid-chat; a note, a dream or an edit shows from the next
session.

Memory is a tree of files (see `docs/prd/memory-tree.md`). `MEMORY.md` is the root: a
`## Hard rules` section, then a links block naming the hubs. It goes into every session's
prompt, capped at 4000 characters, so the hard rules always apply; the prompt tells the
agent to start there and follow the links blocks down to the file it needs, which it
reads with a shell command. Only the dream writes `memory/` (including `MEMORY.md`); it
never touches `AGENTS.md`.

On first start, the files below are copied from the old `/app/data/memory/`, and
`AGENTS.md` is written from the template in `aug/core/workspace_template/` with the old
`self.md` as its persona. The old folder is left in place.

---

## The tree

```
MEMORY.md            root: ## Hard rules, then links to the hubs
├── user.md          hub
│   └── home.md      leaf (a leaf links nothing)
├── context.md       hub
└── self.md          hub
notes.md             outside the tree: the notes waiting for the dream
archive/             outside the tree: retired files, never read by the dream
```

- Every file but the root has one parent; at most two levels under the root.
- A parent ends with its links block, one line per child, written only by code:

  ```
  <!-- links -->
  → home.md: the flat, the landlord, the boiler
  <!-- /links -->
  ```

- Files are flat in `memory/`: the tree lives in the links blocks, not in folders.
- Files may mention each other as `[[file.md]]`; the tree does not depend on it.
- A file written by hand that nothing links to is linked from the root on the next run.

### Migration

At startup (`aug/core/workspace.py`), a `MEMORY.md` in the old flat-index format (or
none) becomes a root once: every top-level file except `notes.md` becomes a hub, its
summary taken from its line in the old index (else a default, else its first line), and
the hard rules start empty. The old index is kept as `archive/index-before-tree.md`, and
the weekly dream's `reflections.md` and `reflections-archive-*.md` move to `archive/`.
Nothing is overwritten (a taken name gets a `-1` suffix), nothing is restructured, and a
second boot changes nothing.

---

## The hubs a fresh install starts with

### `self.md` — Agent identity

The agent's stable sense of self: character, voice, values, how it relates to this
person. First-person prose. No user facts, no operational rules.

### `user.md` — Stable user reference

Everything worth knowing about this person: stable facts, preferences, rules, household,
systems, tools, accounts. Nothing with an expiry date: that belongs in `context.md`. As it
grows, the dream splits it into leaves (`home.md`, `work.md`, …).

### `context.md` — Live working memory

What is happening now. Every entry carries an ISO date `[YYYY-MM-DD]`; the dream removes
entries for events that have passed or are older than about six weeks. The dates are what
make pruning possible.

### `notes.md` — Raw capture ring buffer

Timestamped notes the agent took with the `note` tool, waiting for the dream. Never in the
prompt, outside the tree. Capped at 500 lines (oldest dropped). The dream removes the
notes it filed; notes written while it runs stay.

---

## The dream — nightly at 03:00 UTC

A job (`dream_light` in `aug/core/jobs.py`) on `NEW_CONVERSATION_PROFILE`, running
`run_light_consolidation` in `aug/core/memory.py`. A run missed while AUG was down
happens at the next startup. It is a fixed workflow, not an agent: no tools, no shell.

1. **Skip** when `notes.md` is empty: no model call, no write.
2. **Plan** (one `oneshot`, `ModelTier.MEDIUM`): the notes, the map (every file with its
   parent, size and summary, built by code) and the hard rules in; out, a `<plan>` naming
   the existing files to edit, the new files to create (each with a parent and a
   summary), and whether the hard rules change. An empty plan files the notes with no
   edit.
3. **Edit** (one `oneshot`, `ModelTier.MEDIUM`): the notes, the plan, and the bodies of
   the planned files and their parents in; out, `<ops>`: `replace` (one exact fragment),
   `append` (at the end, or of a section), `create`, `rewrite` (splits and restructures
   only), `summary` (a file's line in its parent's links block) and `root_rules`. The
   model sees bodies only, never a links block, and returns only what changes.
4. **Validate and apply**, in memory, in order: names are `[a-z0-9-]+.md` inside
   `memory/`; nothing targets the root, `notes.md`, `archive/` or a links block; only
   planned files are edited; `create` needs a new name and an existing (or earlier
   created) parent within the depth limit; `replace` needs its fragment exactly once; the
   built root stays within 4000 characters. Code then updates the parents' links blocks
   (other children's lines byte-identical) and rebuilds the root.
5. **Write**, all or nothing: abort if any planned file, a parent shown with one, or the
   root changed on disk since it was read (a direct edit). Each changed file is staged as
   a temporary file and renamed into place; if any step fails, the files already renamed
   get their old text back and files created by the run are removed. Then the consumed
   notes are dropped.

Any failed check or unparseable answer writes nothing and keeps the notes. A failed
attempt is retried once at once (at most four calls a night); if the retry fails too, the
job logs it and the notes wait for the next run. The user is never alerted.

---

## The `note` tool

The single write mechanism during a conversation. If a fact, preference, correction,
pattern, or operational detail might be useful to remember next time, it gets noted. The
agent edits a memory file directly only when the user explicitly asks for something to be
saved at once; the dream tolerates such edits.

Explicit prohibition: credentials, passwords, tokens, API keys, or anything resembling a
secret must never be recorded — even if the user mentions them directly.

Notes are raw capture. The dream decides where they end up, not the agent mid-session.

---

## LLM constraints and how they shape this design

**Context window is finite.**
Only the root goes into every conversation, capped at 4000 characters; the agent reads
the other files when it needs them, and the dream splits a file that grows too big. A
concise file is more valuable than an exhaustive one.

**LLMs do not learn between sessions.**
Nothing persists unless written to disk. Every observation not written is permanently
lost. The write mechanisms are load-bearing in a way human memory is not.

**LLMs are prone to sycophancy and recency bias.**
The dream records only what the notes state, and prefers small edits to rewrites, so
memory changes slowly.

**LLMs confabulate.**
The agent should write only what it has actually observed. The dream's prompt enforces
this — speculation has no place in these files.

**LLMs have no sense of elapsed time.**
ISO date prefixes on context entries are the only temporal grounding. They enable the
pruning logic that keeps `context.md` from growing unboundedly.

---

## What this system is not

- Not a conversation log. Logs produce retrieval thinking, not relational thinking.
- Not a preference database. `user.md` captures the person, not a flat list of settings.
- Not rigidly structured. Files are free-form Markdown — the agent writes like a person
  with a notebook, not like a system filling in fields.
- Not static. All files are living documents the agent reads and writes as a first-class
  part of its operation.
