# PRD: Memory Tree and Dream v2

## Problem Statement

Long-term memory was a handful of flat files (`user.md`, `context.md`, `self.md`) plus an
index, and the nightly dream rewrote whole files in one model call. Memory could not grow
past a few files without bloating every prompt; the model echoed every file it touched, so
the nightly cost grew with the size of memory, not with what changed; and whatever the
model returned went to disk unchecked, so one bad answer could drop facts or whole files.
Hard rules the user wants applied in every conversation had no fixed home.

## Solution

Long-term memory is a tree of markdown files. During conversations the agent saves short
notes. Once a night, a fixed workflow (not an agent) files those notes into the tree as
small, validated edits: it can create files and edit existing ones. Code, not the model,
decides what reaches the disk.

Goals:
- Memory can grow to any number of topic files, and the agent reads only the ones it needs.
- Hard rules are always in the agent's prompt.
- The nightly process cannot write outside the memory folder, delete files, or lose files
  from the tree.
- The nightly cost scales with what changed, not with the size of memory.
- AUG's memory is the only memory store: no harness-side memories.

Concepts:
- **Note**: one line the agent saves during a conversation with the note tool.
- **Root**: `MEMORY.md`. Always included in the session prompt.
- **Hub**: a file linked directly from the root (for example `user.md`, `context.md`,
  `self.md`).
- **Leaf**: a file under a hub (for example `home.md` under `user.md`).
- **Body**: a file's text without its links block.
- **Links block**: a marked section at the end of a file listing its children. Code writes
  it; the model never sees or edits it.
- **Map**: a list of every file in the tree with its parent, one-line summary and size.
  Code builds it.
- **Edit op**: one change the model asks for (create, replace, append, rewrite, summary).

## User Stories

1. As a user, I want the assistant to remember any number of topics without every
   conversation's prompt growing, so that memory scales with use.
2. As a user, I want my hard rules in every conversation, so that the assistant never
   forgets them.
3. As a user, I want a bad nightly run to change nothing, so that I never lose memory to
   one wrong model answer.
4. As a user, I want to edit a memory file by hand without the nightly run overwriting
   my edit.
5. As a user, I want the nightly cost to depend on what changed, not on how much is
   remembered.
6. As a user upgrading, I want my existing memory files and their index lines kept.

## Implementation Decisions

### Structure
- R1. Every file except the root has exactly one parent.
- R2. Max depth: 2 levels under the root (root → hub → leaf).
- R3. Each parent ends with a links block between `<!-- links -->` and `<!-- /links -->`,
  one line per child: `→ <file>: <summary>`.
- R4. Files may cross-reference each other in text as `[[file.md]]`. The tree does not
  depend on these links.
- R5. The root has two parts: a `## Hard rules` section (hand-editable, or replaced by the
  dream via `root_rules`) and the hub links. Limit: 4000 characters.
- R6. `archive/` holds retired files. It is outside the tree and never read by the dream.

### Capture
- R7. The note tool is the default way to remember something.
- R8. The agent edits memory files directly only when the user explicitly asks for it to
  be saved immediately. The dream must tolerate such edits.
- R9. `notes.md` keeps up to 500 lines. When full, the oldest lines are dropped.

### Dream (nightly workflow)
- R10. Runs once a night. Skips when `notes.md` is empty.
- R11. **Step 1, plan** (one model call). Input: notes, the map, and the current hard
  rules. Output: the existing files to edit, and the new files to create (each with a
  parent and a summary). A file that has grown too big may be split: rewrite it and
  create children.
- R12. **Step 2, edit** (one model call). Input: notes, the plan, and the bodies of the
  planned existing files plus their parents. Output: a list of edit ops, plus optional
  `root_rules`. The model returns only what changes, never untouched text.

  | Op | Fields | Meaning |
  |---|---|---|
  | `create` | file, parent, summary, text | new file |
  | `replace` | file, old, new | replace one exact fragment of the body |
  | `append` | file, text, optional section heading | add text at the end of the body, or at the end of that section |
  | `rewrite` | file, text | replace the whole body; only for splits or restructures |
  | `summary` | file, text | change the file's line in its parent's links block |

  The ops are tags the code parses strictly:
  ```
  <op type="replace" file="x.md"><old>…</old><new>…</new></op>
  <op type="create" file="x.md" parent="user.md" summary="…">…</op>
  <op type="append" file="x.md" section="## Heading">…</op>
  <op type="rewrite" file="x.md">…</op>
  <op type="summary" file="x.md">…</op>
  <root_rules>…</root_rules>
  ```
- R13. Prompt rules for the model: record only observed facts, never invent; each fact
  lives in exactly one file; prefer `replace`/`append` over `rewrite`; every `context.md`
  entry carries a date, and entries for events that have passed or are older than 6 weeks
  are removed; `self.md` holds only the agent's identity and behaviour; never store
  secrets.
- R14. The dream runs on the `MEDIUM` model tier.

### Validation (code)
- R15. File names must match `[a-z0-9-]+.md` and resolve inside the memory folder.
- R16. Ops cannot target the root, `notes.md`, anything in `archive/`, or a links block.
- R17. `create`: the file must not exist yet; the parent must exist or be created earlier
  in the same run; depth stays within R2; no cycles. Every other op needs the file to
  exist.
- R18. `replace`: `old` must occur exactly once in the body at the moment the op is
  applied. Ops apply in order, in memory.
- R19. No deletions.
- R20. The built root must not exceed R5's limit.
- R21. If any planned file (or a parent shown with it, or the root) changed on disk
  between being read and being written (a direct edit, R8), the run aborts.
- R22. Any failed check or unparseable output: nothing is written and the notes are kept.
  The error is logged.
- R22a. Unparseable includes leftover format markup: an op's text (`text`, `old`, `new`,
  a summary, the hard rules) holding an opening or closing `op`, `old`, `new` or
  `root_rules` tag, in any case, with or without attributes and whitespace, fails the
  whole answer. A summary must be one line. Other HTML and markdown (`<code>`, `<b>`,
  `a < b`) is ordinary text.

### Write (code)
- R23. All-or-nothing across files: keep the files the run touches as they were read;
  stage every file as a temp file, then rename each into place; if anything fails
  partway, restore them. Each single write is atomic.
- R24. After the ops are applied: update the links blocks of the parents involved (lines
  for other children stay byte-identical); rebuild the root from its hard rules and hub
  links; link any file that cannot be reached from the root from the root itself.
- R25. `notes.md` changes only after every write has succeeded. Then only the notes this
  run consumed are removed; notes added during the run stay.
- R26. A failed run never alerts the user. It retries once right away; if that also
  fails, the next attempt is the next night's run.

### Session prompt
- R27. The session prompt includes the root, capped at 4000 characters. It tells the agent
  that memory is a tree: start from the root and follow the links blocks.

### Migration (first boot)
- R28. Existing installs: every top-level memory file except `notes.md` becomes a hub
  under a generated root; each hub's summary comes from its current line in `MEMORY.md`;
  the hard rules section starts empty; existing reflection files (`reflections.md`,
  `reflections-archive-*.md`) move to `archive/` without ever overwriting; no automatic
  restructuring; the migration is idempotent. The old index is kept in `archive/`.

### Models and harness memory
- `ModelTier.MEDIUM`.
- Claude Code uses CLI aliases.
- Codex profiles name model families, resolved from Codex's model list.
- Claude Code auto-memory is off, and Codex memories stay off.
- Configurable values, if any are ever needed, go in `settings.json`, never in
  environment variables. The limits (depth, root size, notes cap) are module constants.

## Testing Decisions

Tests mock the model at `oneshot` and run against a temporary workspace.

Success criteria:
- S1. With notes present, one run applies the right ops, and `notes.md` keeps only the
  notes added during the run.
- S2. With no notes, there are no model calls and no writes.
- S3. After any run, every file is reachable from the root and depth is ≤ 2 (tested).
- S4. Invalid output results in zero writes, and the notes are retained (tested): a bad
  name, path traversal or a protected file; a links-block edit; a depth or cycle
  violation; a `replace` whose fragment occurs 0 or 2+ times; `create` of an existing
  file; an oversize root; a file changed on disk mid-run.
- S5. A failure injected partway through writing leaves every memory file and `notes.md`
  byte-identical to their state before the run (tested).
- S6. Links-block lines for untouched children are byte-identical before and after a run
  (tested).
- S7. The root is always in the session prompt and never exceeds 4000 characters.
- S8. At most two `MEDIUM` calls per night, or four with the retry. Output tokens are
  proportional to the edits (no full-file echo unless `rewrite`).
- S9. The migration is idempotent and loses no file or index summary (tested).
- S10. `make check` passes.

Also tested: a happy path with each op type, splitting a file, ops applying in order, the
retry (first attempt invalid then valid; both invalid), and notes added during a run.

## Out of Scope

- An agentic dream (tool use, shell, free file access).
- Deleting or moving memory files automatically.
- Vector search or embeddings.
- Weekly deep reflection.
- Validating cross-links inside file text.

## Further Notes

- The model never sees a links block: it gets bodies, and the code re-attaches the blocks.
- A file written by hand that nothing links to is linked from the root on the next run.

---

# Addendum: Memory Layers, Gardener and Hygiene

## Problem Statement

The nightly dream files new notes into the memory tree, but it never revisits what is
already there. Over time files collect duplicates, stale facts and content that belongs
elsewhere, and summaries in links blocks drift from the files they describe.

## Solution

Define what memory is for, add a gardening step that reviews a few existing files each
night, and move the hygiene rules that need no judgement from the prompt into code.

Goals:
- Memory stays clean for months and years without manual edits.
- Each kind of knowledge has one home, and memory holds only facts.
- Summaries always describe their file.
- Expired items leave the live tree without anyone asking.
- Memory files stay pleasant for a human to read.

Non-goals:
- An agentic dream: it stays a fixed workflow with validated edit ops.
- Writing outside the memory folder: the dream never edits the persona file or skills.
- Automatic restructuring of existing installs: a one-time cleanup is the operator's job.
- A "hard rule" flag on the note tool.

Concepts:
- **Persona file**: the always-loaded file describing the agent's identity and way of
  working (`AGENTS.md`). Only the user edits it.
- **Hard rules**: the `## Hard rules` section of the root. Always in the prompt.
- **Memory**: the tree of topic files, read on demand.
- **Skills**: procedures and how-tos for systems and services.
- **Gardening**: reviewing existing memory files for duplicates, stale facts and
  misplaced content.
- **Review state**: a code-owned record of when each file was last gardened.

## Implementation Decisions

### Layers
- L1. Memory holds facts about the user's world: people, places, possessions,
  preferences, history and current affairs.
- L2. A rule the user wants applied always belongs in hard rules, not in a memory file.
- L3. The agent's own behaviour belongs in the persona file. Procedures and how-tos
  belong in skills. Neither is stored in memory.
- L4. The dream prompts state L1–L3. The rule "`self.md` holds only the agent's identity
  and behaviour" (R13) is removed, and `self.md`, if present, is an ordinary file.
- L5. A note that is a procedure or a behaviour rule is never silently dropped: a
  user-stated rule goes to hard rules; anything else is filed as a fact under the most
  relevant topic.

### Gardener
- G1. Each nightly run has a gardening step, which also runs when there are no notes
  (this replaces R10's skip: only the notes step is skipped). It runs after the notes
  step and is a separate transaction: a gardening failure never undoes the notes step.
- G2. Code picks the 2 files with the oldest review time; never-reviewed files count as
  oldest, and ties go to the larger file. The root, `notes.md` and `archive/` are
  excluded.
- G3. One `MEDIUM` call. Input: the picked bodies, the map, the hard rules and today's
  date. Output: the same edit ops as the notes step, plus optional `root_rules`.
  `append` may target any file on the map (with the `summary` op H2 then requires).
  Every other op is limited to the picked files and files created in the same step.
- G4. Prompt rules for gardening: remove duplicates (keep the fact in its best home);
  remove facts that are superseded or about events that have passed; move misplaced
  content (rules to hard rules, other topics via `append` to the right file); tighten
  wording without losing facts; never invent; when unsure, keep.
- G5. Facts that can go stale carry a date (`as of YYYY-MM`). The notes step adds it,
  and the gardener uses it.
- G6. Same validation (R15–R22) and the same all-or-nothing write (R23) as the notes
  step. Retry once, never alert.
- G7. The review state is updated only after a successful write, or after a valid answer
  with no ops. It lives in `memory/.review-state.json`, a code-owned file whose name
  can't match a memory file. The dream never reads it as memory.

### Hygiene (code)
- H1. Entries in `context.md` shaped `- [YYYY-MM-DD] …` with a date more than 6 weeks
  old are removed by code at write time, inside the same all-or-nothing write as the
  step that writes. They are appended to `archive/context-expired.md`, never deleted.
  An item that is still live must have its date refreshed by the model. (This replaces
  the 6-week part of R13's `context.md` rule.)
- H2. Any file whose body changes in a run must get a `summary` op in the same run,
  unless it was created in that run. A missing summary fails validation. Hub summaries
  update the root's hub lines.
- H3. Links block lines are a Markdown list: `- <file>: <summary>` (this replaces R3's
  `→` form). Code converts existing `→` lines when it next writes their block, keeping
  the rest of each line; the parser accepts both forms.

### Note tool
- N1. The note tool description says: notes are filed nightly into topic files, which
  are read on demand and are not part of the prompt; a rule the user wants applied
  always should be noted as such, and it lands in hard rules; procedures belong in
  skills, not notes.

### Limits
The limits (2 files per night, 6 weeks) are module constants in `aug/core/memory.py`.

## Testing Decisions

Tests mock the model at `oneshot` and run against a temporary workspace with a fake
clock.

Success criteria:
- S1. A run with no notes still gardens 2 files and updates the review state (tested).
- S2. Over N nights every file is reviewed at least once every ⌈files/2⌉ nights (tested
  with a fake clock).
- S3. A gardening failure leaves the notes step's result and every file byte-identical to
  their state after the notes step (tested).
- S4. A context entry older than 6 weeks leaves the live file and appears in
  `archive/context-expired.md`. Newer and undated lines are untouched (tested).
- S5. A changed body without a `summary` op fails validation and writes nothing (tested).
- S6. Links blocks are written as a Markdown list, and old `→` blocks convert without
  losing any line (tested).
- S7. At most 3 `MEDIUM` calls per night, or 6 with retries.
- S8. `make check` passes.

These replace the original S2 (no notes: no model calls) and S8 (two calls a night).
