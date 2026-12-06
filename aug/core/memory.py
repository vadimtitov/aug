"""Long-term memory: a tree of markdown files, the notes, and the nightly dream.

Files, in workspace/memory/ (the dream writes nothing outside it):
  MEMORY.md   — The root.  A ``## Hard rules`` section, then a links block naming the
                hubs.  It goes into every session's prompt, capped at
                MEMORY_INDEX_MAX_CHARS.
  user.md, context.md, self.md, …
              — Hubs, linked from the root.  A hub may link leaves; a leaf links nothing
                (at most MAX_DEPTH levels under the root).
  notes.md    — Ring buffer of raw notes the agent took (the note tool).  Outside the
                tree; the dream removes the notes it filed.
  archive/    — Retired files.  Outside the tree; the dream never reads it, but code
                appends expired context entries to archive/context-expired.md.
  .review-state.json
              — When the gardener last reviewed each file.  Code-owned, never memory.

A parent ends with its links block, one line per child, written only by code:

    <!-- links -->
    - home.md: the flat, the landlord, the boiler
    <!-- /links -->

(Older blocks used ``→ `` for ``- ``; both are read, and a block is written as a list.)

The dream (``run_light_consolidation``, a nightly job in aug/core/jobs.py) is a fixed
workflow, not an agent, in two steps, each its own transaction:

- the notes step: one MEDIUM ``oneshot`` plans which files the notes touch, a second
  returns small edit ops on those files' bodies (the model never sees a links block);
- the gardening step: one MEDIUM ``oneshot`` reviews the GARDEN_FILES files reviewed
  longest ago and returns the same edit ops.

Code validates every op, applies them in order in memory, moves expired context entries
to the archive, rebuilds the links blocks and the root, and writes every changed file
or none of them.  A failed attempt writes nothing (and keeps the notes); each step is
retried once.
"""

import html
import json
import logging
import os
import re
import tempfile
import threading
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from aug.core.harness.base import Harness
from aug.core.harness.types import ModelTier
from aug.core.prompts import (
    DREAM_EDIT_PROMPT,
    DREAM_GARDEN_PROMPT,
    DREAM_PLAN_PROMPT,
    DREAM_SYSTEM,
)
from aug.utils.data import MEMORY_DIR

logger = logging.getLogger(__name__)

ROOT = "MEMORY.md"
NOTES = "notes.md"
ARCHIVE = "archive"
CONTEXT = "context.md"
# Where expired context entries go, appended, never deleted.
CONTEXT_EXPIRED = f"{ARCHIVE}/context-expired.md"
# When each file was last gardened.  Its name can never be a memory file's.
REVIEW_STATE = ".review-state.json"
LINKS_OPEN = "<!-- links -->"
LINKS_CLOSE = "<!-- /links -->"
HARD_RULES_HEADING = "## Hard rules"
# The root is cut to this many characters in the session prompt, and the dream never
# writes a longer one.
MEMORY_INDEX_MAX_CHARS = 4000
# Levels under the root: root → hub → leaf.
MAX_DEPTH = 2
# Files the gardener reviews each night.
GARDEN_FILES = 2
# A context entry "- [YYYY-MM-DD] …" dated longer ago than this leaves context.md.
CONTEXT_EXPIRY = timedelta(weeks=6)

_NOTES_MAX_LINES = 500
_ATTEMPTS = 2
# The plan prompt suggests splitting a file past this size.
_SPLIT_HINT_CHARS = 4000
_NAME = re.compile(r"[a-z0-9-]+\.md")
_LINKS_BLOCK = re.compile(
    rf"(?:^|\r?\n){re.escape(LINKS_OPEN)}\r?\n(.*?){re.escape(LINKS_CLOSE)}\s*\Z", re.DOTALL
)
# "- file: summary"; older blocks used "→" for "-".
_LINK = re.compile(r"(?:→\s*|-\s+)(\S+?)\s*(?::\s*(.*))?")
_OLD_LINK_MARK = "→"
_DATED_ENTRY = re.compile(r"\s*- \[(\d{4}-\d{2}-\d{2})\].*")
_PLAN_ITEM = re.compile(r"<(edit|create|root_rules)\b([^>]*?)/>")
_OP_ITEM = re.compile(r"<op\b([^>]*)>(.*?)</op>|<root_rules>(.*?)</root_rules>", re.DOTALL)
# old and new are taken exactly as written, but for one line break just inside a tag.
_REPLACE_BODY = re.compile(r"\s*<old>\n?(.*?)\n?</old>\s*<new>\n?(.*?)\n?</new>\s*", re.DOTALL)
_ATTR = re.compile(r'\s*([a-z_]+)="([^"]*)"')
# An opening or closing tag of the op format, left over inside an op's text; an unclosed
# one too ("x <op"), but not a longer tag name ("<option>", "<ops-log>").
_FORMAT_TAG = re.compile(r"<\s*/?\s*(?:op|old|new|root_rules)(?![\w-])", re.IGNORECASE)
_OP_ATTRS = {
    "create": ({"file", "parent", "summary"}, set()),
    "replace": ({"file"}, set()),
    "append": ({"file"}, {"section"}),
    "rewrite": ({"file"}, set()),
    "summary": ({"file"}, set()),
}


class DreamError(Exception):
    """The model's output, or the memory folder, failed a check: nothing was written."""


# notes.md is read and rewritten by the note tool (which may run in a worker thread)
# and by the dream; one at a time, so neither loses the other's change.
_NOTES_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Initialisation and notes
# ---------------------------------------------------------------------------


def init_memory_files() -> None:
    """Create memory files with defaults if they don't exist yet."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    (MEMORY_DIR / ARCHIVE).mkdir(exist_ok=True)
    _init("self.md", "")
    _init("user.md", _USER_MD)
    _init("context.md", _CONTEXT_MD)
    _init(NOTES, "")


def append_note(content: str) -> None:
    """Append a timestamped note, dropping oldest entries beyond the cap."""
    now = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    path = MEMORY_DIR / NOTES
    with _NOTES_LOCK:
        current = path.read_text().strip() if path.exists() else ""
        lines = [line for line in current.splitlines() if line.strip()]
        lines.append(f"[{now}] {content}")
        if len(lines) > _NOTES_MAX_LINES:
            lines = lines[-_NOTES_MAX_LINES:]
        path.write_text("\n".join(lines) + "\n")


def cap_memory_index(text: str) -> str:
    """*text* cut to MEMORY_INDEX_MAX_CHARS, at a line break."""
    text = text.strip()
    if len(text) <= MEMORY_INDEX_MAX_CHARS:
        return text
    cut = text[:MEMORY_INDEX_MAX_CHARS]
    return cut[: cut.rfind("\n")] if "\n" in cut else cut


# ---------------------------------------------------------------------------
# The tree's file format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Link:
    """One line of a links block.  *line* is kept as read, so a line nobody changed is
    written back byte for byte; *child* is None for a line that names no file."""

    child: str | None
    summary: str
    line: str

    @classmethod
    def to(cls, child: str, summary: str) -> "Link":
        summary = " ".join(summary.split())
        return cls(child, summary, f"- {child}: {summary}" if summary else f"- {child}")


def split_links(text: str) -> tuple[str, list[Link]]:
    """A file's body and the lines of its links block (none when it has no block)."""
    m = _LINKS_BLOCK.search(text)
    if not m:
        return text.strip(), []
    links = []
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        parsed = _LINK.fullmatch(line.strip())
        child = parsed.group(1) if parsed else None
        summary = (parsed.group(2) or "").strip() if parsed else ""
        links.append(Link(child, summary, line))
    return text[: m.start()].strip(), links


def join_links(body: str, links: list[Link]) -> str:
    """A file's text: its body, then its links block when it has children.  An old
    ``→`` line is written as a list item, its text after the mark kept as it was."""
    body = body.strip()
    if not links:
        return f"{body}\n" if body else ""
    block = "\n".join([LINKS_OPEN, *(_list_line(link.line) for link in links), LINKS_CLOSE])
    return f"{body}\n\n{block}\n" if body else f"{block}\n"


def parse_root(text: str) -> tuple[str, list[Link]]:
    """The root's hard rules and its hub links."""
    body, links = split_links(text)
    _, heading, rules = body.partition(HARD_RULES_HEADING)
    return (rules if heading else body).strip(), links


def build_root(rules: str, links: list[Link]) -> str:
    rules = rules.strip()
    return join_links(f"{HARD_RULES_HEADING}\n\n{rules}" if rules else HARD_RULES_HEADING, links)


def is_tree_root(text: str) -> bool:
    """True for a root in the tree format, False for the flat index it replaced."""
    return LINKS_OPEN in text or text.lstrip().startswith(HARD_RULES_HEADING)


def excerpt(body: str) -> str:
    """A summary for a file that has none: its first line, without heading marks."""
    line = next((x.strip().lstrip("#").strip() for x in body.splitlines() if x.strip()), "")
    return line[:80]


# ---------------------------------------------------------------------------
# The dream
# ---------------------------------------------------------------------------


async def run_light_consolidation(harness: Harness) -> bool:
    """The nightly dream: file the notes into the memory tree, then garden it.

    The two steps are separate transactions, each tried at most twice; a failed
    attempt writes nothing.  The notes step is skipped when there are no notes; the
    gardening step always runs, and its failure is only logged.  Returns False when
    there were no notes, True when the notes were filed; raises DreamError when the
    notes step failed twice, leaving the notes for the next run."""
    if (MEMORY_DIR / NOTES).is_symlink():
        raise DreamError(f"{NOTES} is a symlink, not a memory file; nothing read")
    has_notes = bool(_read(NOTES).strip())
    filed = has_notes and await _retried("notes", lambda: _file_notes(harness))
    if not has_notes:
        logger.info("dream: no notes, skipping the notes step.")
    await _retried("gardening", lambda: _garden(harness))
    if has_notes and not filed:
        raise DreamError(f"the notes step failed {_ATTEMPTS} times; nothing written, notes kept")
    return has_notes


def pick_for_garden(tree: "MemoryTree", reviewed: dict[str, str]) -> list[str]:
    """The GARDEN_FILES files reviewed longest ago: never-reviewed first, then the
    larger file.  *reviewed* maps a file to when it was last reviewed (ISO time)."""
    return sorted(
        tree.files(), key=lambda name: (reviewed.get(name, ""), -len(tree.raw[name]), name)
    )[:GARDEN_FILES]


@dataclass(frozen=True)
class PlannedCreate:
    file: str
    parent: str
    summary: str


@dataclass(frozen=True)
class Plan:
    edits: tuple[str, ...] = ()
    creates: tuple[PlannedCreate, ...] = ()
    root_rules: bool = False

    @property
    def files(self) -> set[str]:
        return {*self.edits, *(c.file for c in self.creates)}

    def is_empty(self) -> bool:
        return not (self.edits or self.creates or self.root_rules)

    def render(self) -> str:
        lines = [f'<edit file="{name}"/>' for name in self.edits]
        lines += [
            f'<create file="{c.file}" parent="{c.parent}" summary="{html.escape(c.summary)}"/>'
            for c in self.creates
        ]
        if self.root_rules:
            lines.append("<root_rules/>")
        return "\n".join(lines)


@dataclass(frozen=True)
class Scope:
    """The files one step's ops may target.  A file the step created may always be
    edited."""

    edit: frozenset[str]  # by any op
    create: frozenset[str] | None = None  # the names it may create; None: any new name
    append: frozenset[str] = frozenset()  # by append only (and the summary H2 asks for)

    @classmethod
    def of(cls, plan: Plan) -> "Scope":
        return cls(frozenset(plan.edits), frozenset(c.file for c in plan.creates))


@dataclass(frozen=True)
class Op:
    """One edit the model asked for.  *kind* is an op type, or "root_rules"."""

    kind: str
    file: str
    text: str = ""
    old: str = ""
    parent: str = ""
    summary: str = ""
    section: str = ""


def parse_plan(text: str) -> Plan:
    """The plan in the model's answer.  Raises DreamError unless it is exactly one
    <plan> block holding only plan items."""
    edits: list[str] = []
    creates: list[PlannedCreate] = []
    root_rules = False
    for kind, attrs in _items(_PLAN_ITEM, _block("plan", text)):
        values = _attrs(attrs)
        if kind == "root_rules":
            _expect(values, set(), kind)
            root_rules = True
        elif kind == "edit":
            _expect(values, {"file"}, kind)
            edits.append(values["file"])
        else:
            _expect(values, {"file", "parent", "summary"}, kind)
            creates.append(PlannedCreate(values["file"], values["parent"], values["summary"]))
    return Plan(tuple(dict.fromkeys(edits)), tuple(creates), root_rules)


def parse_ops(text: str) -> list[Op]:
    """The edit ops in the model's answer, in order.  Raises DreamError unless it is
    exactly one <ops> block holding only well-formed ops."""
    ops = []
    for attrs, content, rules in _items(_OP_ITEM, _block("ops", text)):
        if rules is not None:
            ops.append(Op("root_rules", ROOT, text=rules.strip()))
            continue
        values = _attrs(attrs)
        kind = values.pop("type", "")
        if kind not in _OP_ATTRS:
            raise DreamError(f"unknown op type {kind!r}")
        required, optional = _OP_ATTRS[kind]
        _expect(values, required, kind, optional)
        if kind == "replace":
            m = _REPLACE_BODY.fullmatch(content)
            if not m:
                raise DreamError(f"replace on {values['file']}: needs <old>…</old><new>…</new>")
            ops.append(Op(kind, values["file"], old=m.group(1), text=m.group(2)))
        else:
            ops.append(Op(kind, text=content.strip(), **values))
    for op in ops:
        _check_op_text(op)
    return ops


class MemoryTree:
    """The memory folder as one dream attempt sees it, read once.  Ops change it in
    memory; ``commit()`` writes the result."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.raw: dict[str, str] = {}  # every file read, as it was read
        self.bodies: dict[str, str] = {}
        self.links: dict[str, list[Link]] = {}
        self.parent: dict[str, str] = {}
        self.depth: dict[str, int] = {ROOT: 0}
        self.touched: set[str] = set()
        self.created: set[str] = set()
        self.summarized: set[str] = set()
        self.archived: dict[str, str] = {}  # new text of files in archive/
        self._load()

    # -- reading ----------------------------------------------------------------

    def files(self) -> list[str]:
        """Every file in the tree, depth first, the root excepted."""
        order: list[str] = []

        def walk(parent: str) -> None:
            for link in self.links.get(parent, []):
                if self.parent.get(link.child or "") == parent:
                    order.append(link.child)
                    walk(link.child)

        walk(ROOT)
        return order

    def render_map(self) -> str:
        """Every file with its parent, size and summary, for the plan prompt."""
        lines = []
        for name in self.files():
            parent = self.parent[name]
            indent = "  " * (self.depth[name] - 1)
            size = len(self.bodies[name])
            lines.append(f"{indent}- {name} (parent {parent}, {size} chars): {self.summary(name)}")
        return "\n".join(lines) or "(no files)"

    def summary(self, name: str) -> str:
        link = self._link(name)
        return link.summary if link else ""

    def rules(self) -> str:
        return self._rules

    # -- validation --------------------------------------------------------------

    def check_plan(self, plan: Plan) -> None:
        for name in plan.edits:
            self._check_editable(name)
        planned: set[str] = set()
        for create in plan.creates:
            self._check_new(create.file, planned)
            planned.add(create.file)
        # A parent may be a file the same plan creates, listed before or after it; the
        # ops still have to create the parent first.
        for create in plan.creates:
            if create.parent not in self.depth and create.parent not in planned:
                raise DreamError(f"{create.file}: parent {create.parent} does not exist")

    def apply(self, ops: list[Op], scope: Scope) -> None:
        """Apply *ops* in order, each on a file *scope* allows.  Raises DreamError at the
        first op that fails a check, or when a changed file has no summary op (H2)."""
        for op in ops:
            for text in (op.text, op.old, op.summary, op.section):
                if LINKS_OPEN in text or LINKS_CLOSE in text:
                    raise DreamError(f"{op.kind} on {op.file}: touches a links block")
            if op.kind == "root_rules":
                self._rules = op.text
                self.touched.add(ROOT)
                continue
            if op.kind == "create":
                if scope.create is not None and op.file not in scope.create:
                    raise DreamError(f"create {op.file}: the file is not in the plan")
                self._create(op.file, op.parent, op.summary, op.text)
                continue
            allowed = op.file in scope.edit or op.file in self.created
            if not allowed and not (op.kind in ("append", "summary") and op.file in scope.append):
                raise DreamError(f"{op.kind} on {op.file}: not a file this step may change")
            self._check_editable(op.file)
            if op.kind == "replace":
                self._replace(op.file, op.old, op.text)
            elif op.kind == "append":
                self._append(op.file, op.text, op.section)
            elif op.kind == "rewrite":
                self.bodies[op.file] = op.text
            else:
                self._set_summary(op.file, op.text)
                self.summarized.add(op.file)
            self.touched.add(op.file)
        # Ops may assemble a marker out of pieces no single op holds.
        for name in self.touched - {ROOT}:
            before = split_links(self.raw.get(name, ""))[0]
            for marker in (LINKS_OPEN, LINKS_CLOSE):
                if self.bodies[name].count(marker) > before.count(marker):
                    raise DreamError(f"the ops on {name} write a links block marker")
        # H2: a summary describes its file, so a changed body brings a new summary.
        for name in sorted(self.touched - {ROOT} - self.created):
            changed = self.bodies[name] != split_links(self.raw.get(name, ""))[0]
            if changed and name not in self.summarized:
                raise DreamError(f"{name} changed but has no summary op")
            only_appendable = name not in scope.edit and name in scope.append
            if only_appendable and name in self.summarized and not changed:
                raise DreamError(f"summary on {name}, which the ops did not change")

    def expire_context(self, today: date) -> None:
        """H1: move context entries "- [YYYY-MM-DD] …" dated more than CONTEXT_EXPIRY
        before *today* out of context.md, appending them to CONTEXT_EXPIRED."""
        if CONTEXT not in self.bodies:
            return
        kept, expired = [], []
        for line in self.bodies[CONTEXT].splitlines():
            dated = _DATED_ENTRY.fullmatch(line)
            day = _parse_day(dated.group(1)) if dated else None
            (expired if day and day < today - CONTEXT_EXPIRY else kept).append(line)
        if not expired:
            return
        path = self.folder / CONTEXT_EXPIRED
        # A symlink, the archive folder's or the file's, may lead out of the folder.
        if (self.folder / ARCHIVE).is_symlink() or path.is_symlink():
            raise DreamError(f"{CONTEXT_EXPIRED} is behind a symlink, not an archive file")
        if not path.resolve().is_relative_to(self.folder.resolve()):
            raise DreamError(f"{CONTEXT_EXPIRED} is outside the memory folder")
        old = _read_raw(path)
        if old is not None:
            self.raw[CONTEXT_EXPIRED] = old
        head = old if not old or old.endswith("\n") else f"{old}\n"
        self.archived[CONTEXT_EXPIRED] = (head or "") + "\n".join(expired) + "\n"
        self.bodies[CONTEXT] = "\n".join(kept)
        self.touched.add(CONTEXT)

    # -- writing -----------------------------------------------------------------

    def changes(self) -> dict[str, str]:
        """The new text of every file whose text changed."""
        out = {}
        for name in sorted(self.touched - {ROOT}):
            text = join_links(self.bodies[name], self.links[name])
            if text != self.raw.get(name):
                out[name] = text
        out.update(self.archived)
        # The root is checked even when no op changed it: a hand-edited root may
        # already be too long.  It is written only when something changed it.
        root = build_root(self._rules, self.links[ROOT])
        if len(root.strip()) > MEMORY_INDEX_MAX_CHARS:
            raise DreamError(f"{ROOT} would be {len(root)} characters")
        if ROOT in self.touched and root != self.raw.get(ROOT):
            out[ROOT] = root
        return out

    def commit(self, watched: set[str], consumed_notes: str) -> list[str]:
        """Write every changed file, or none: then drop *consumed_notes* from notes.md.

        Aborts when any written or *watched* file changed on disk since it was read.
        Before anything is replaced, each file's new text and a backup of its old text
        are staged under fresh temporary names; then the new texts are renamed into
        place.  When any step fails, the files already renamed get their backups back by
        rename, so the restore writes nothing (a file this run created is removed), and
        notes.md is left as it was.  Notes are left alone when *consumed_notes* is
        empty.  Returns the names written."""
        writes = self.changes()
        for name in sorted(watched | set(writes)):
            if _read_raw(self.folder / name) != self.raw.get(name):
                raise DreamError(f"{name} changed on disk during the run")
        staged: dict[str, Path] = {}
        backups: dict[str, Path] = {}
        renamed: list[str] = []
        try:
            for name, text in writes.items():
                path = self.folder / name
                path.parent.mkdir(exist_ok=True)  # archive/
                staged[name] = _stage(path.parent, path.name, text)
                if name in self.raw:
                    backups[name] = _stage(path.parent, path.name, self.raw[name])
            for name, partial in staged.items():
                os.replace(partial, self.folder / name)
                renamed.append(name)
            if consumed_notes:
                _drop_notes(consumed_notes)
        except BaseException:
            for name in renamed:
                if name in backups:
                    os.replace(backups.pop(name), self.folder / name)
                else:
                    (self.folder / name).unlink(missing_ok=True)
            raise
        finally:
            for partial in [*staged.values(), *backups.values()]:
                partial.unlink(missing_ok=True)
        return list(writes)

    # -- private -----------------------------------------------------------------

    def _load(self) -> None:
        # A symlink is not a memory file: its target may be in archive/ or outside the
        # folder, so it is never read.
        if (self.folder / ROOT).is_symlink():
            raise DreamError(f"{ROOT} is a symlink, not a memory file")
        root = _read_raw(self.folder / ROOT)
        if root is not None:
            self.raw[ROOT] = root
        self._rules, self.links[ROOT] = parse_root(root or "")
        # Nor is a symlinked hub or leaf read or written.
        on_disk = sorted(
            p.name
            for p in self.folder.glob("*.md")
            if p.is_file()
            and not p.is_symlink()
            and p.name not in (ROOT, NOTES)
            and not p.name.startswith(".")
        )
        for name in on_disk:
            text = _read_raw(self.folder / name) or ""
            self.raw[name] = text
            self.bodies[name], self.links[name] = split_links(text)
        # Follow the links down to MAX_DEPTH; a file linked twice belongs to the first.
        level = [ROOT]
        for depth in range(1, MAX_DEPTH + 1):
            nxt = []
            for parent in level:
                for link in self.links[parent]:
                    if link.child in self.bodies and link.child not in self.parent:
                        self.parent[link.child] = parent
                        self.depth[link.child] = depth
                        nxt.append(link.child)
            level = nxt
        # A file nothing links to (a direct edit) is linked from the root.
        for name in on_disk:
            if name not in self.parent:
                self.links[ROOT].append(Link.to(name, excerpt(self.bodies[name])))
                self.parent[name], self.depth[name] = ROOT, 1
                self.touched.add(ROOT)
        # Each file stays listed by its parent only: another line naming it (a second
        # parent, a cycle, a link past MAX_DEPTH, a repeat) is dropped, so the tree a
        # run writes has one parent per file.
        for name, links in self.links.items():
            seen: set[str] = set()
            kept = []
            for link in links:
                if link.child in self.bodies and (
                    self.parent.get(link.child) != name or link.child in seen
                ):
                    continue
                seen.add(link.child or "")
                kept.append(link)
            if len(kept) != len(links):
                self.links[name] = kept
                self.touched.add(name)

    def _link(self, name: str) -> Link | None:
        parent = self.parent.get(name)
        return next((x for x in self.links.get(parent, []) if x.child == name), None)

    def _check_name(self, name: str) -> None:
        if name in (ROOT, NOTES) or not _NAME.fullmatch(name):
            raise DreamError(f"{name!r} is not a memory file the dream may write")
        if (self.folder / name).resolve().parent != self.folder.resolve():
            raise DreamError(f"{name!r} is outside the memory folder")

    def _check_editable(self, name: str) -> None:
        self._check_name(name)
        if name not in self.bodies:
            raise DreamError(f"{name} does not exist")

    def _check_new(self, name: str, planned: set[str] | None = None) -> None:
        self._check_name(name)
        taken = name in self.bodies or name in (planned or set())
        if taken or os.path.lexists(self.folder / name):
            raise DreamError(f"{name} already exists")

    def _create(self, name: str, parent: str, summary: str, text: str) -> None:
        self._check_new(name)
        if parent == name:
            raise DreamError(f"{name} cannot be its own parent")
        if parent not in self.depth:
            raise DreamError(f"{name}: parent {parent} does not exist")
        depth = self.depth[parent] + 1
        if depth > MAX_DEPTH:
            raise DreamError(f"{name} under {parent} would be {depth} levels deep")
        self.bodies[name], self.links[name] = text, []
        self.parent[name], self.depth[name] = parent, depth
        self.links[parent].append(Link.to(name, summary))
        self.created.add(name)
        self.touched |= {name, parent}

    def _replace(self, name: str, old: str, new: str) -> None:
        count = self.bodies[name].count(old) if old else 0
        if count != 1:
            raise DreamError(f"replace on {name}: the old text occurs {count} times, not once")
        self.bodies[name] = self.bodies[name].replace(old, new)

    def _append(self, name: str, text: str, section: str) -> None:
        body = self.bodies[name].rstrip()
        if not section:
            self.bodies[name] = f"{body}\n{text}" if body else text
            return
        heading = section.strip()
        level = len(heading) - len(heading.lstrip("#"))
        lines = body.splitlines()
        found = [i for i, line in enumerate(lines) if line.strip() == heading]
        if not level or len(found) != 1:
            raise DreamError(f"append on {name}: section {heading!r} found {len(found)} times")
        end = next(
            (
                j
                for j in range(found[0] + 1, len(lines))
                if re.match(rf"#{{1,{level}}}\s", lines[j])
            ),
            len(lines),
        )
        head, tail = lines[:end], lines[end:]
        while head and not head[-1].strip():
            head.pop()
        self.bodies[name] = "\n".join([*head, *text.splitlines(), *(["", *tail] if tail else [])])

    def _set_summary(self, name: str, summary: str) -> None:
        parent = self.parent[name]
        self.links[parent] = [
            Link.to(name, summary) if link.child == name else link for link in self.links[parent]
        ]
        self.touched.add(parent)


# ---------------------------------------------------------------------------
# File defaults
# ---------------------------------------------------------------------------

_USER_MD = """\
Nothing is known about this person yet.
"""

_CONTEXT_MD = """\
## Present
[YYYY-MM-DD] Brief description of current focus.

## Upcoming
- [YYYY-MM-DD] Upcoming event or deadline.

## Recent
- [YYYY-MM-DD] Recent notable event or completed situation.
"""

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


async def _retried(step: str, attempt: Callable[[], Awaitable[list[str]]]) -> bool:
    """Run one step's *attempt* until it succeeds, at most _ATTEMPTS times.  A failed
    attempt has written nothing.  True when an attempt succeeded."""
    for n in range(1, _ATTEMPTS + 1):
        try:
            written = await attempt()
        except DreamError as e:
            logger.warning("dream: %s, attempt %d/%d failed: %s", step, n, _ATTEMPTS, e)
        except Exception:
            logger.exception("dream: %s, attempt %d/%d failed", step, n, _ATTEMPTS)
        else:
            logger.info("dream: %s done, wrote %s", step, ", ".join(written) or "nothing")
            return True
    return False


async def _file_notes(harness: Harness) -> list[str]:
    """One attempt at the notes step: plan, edit, validate, write.  Returns the names
    written."""
    notes = _read(NOTES)
    tree = MemoryTree(MEMORY_DIR)
    clock = _now()
    now = clock.strftime("%Y-%m-%d %H:%M UTC")
    answer = await harness.oneshot(
        DREAM_PLAN_PROMPT.format(
            now=now,
            notes=notes,
            map=tree.render_map(),
            rules=tree.rules() or "(none)",
            split_chars=_SPLIT_HINT_CHARS,
        ),
        ModelTier.MEDIUM,
        system=DREAM_SYSTEM,
    )
    plan = parse_plan(answer)
    tree.check_plan(plan)
    shown = {tree.parent[name] for name in plan.edits}
    shown |= {c.parent for c in plan.creates if c.parent in tree.bodies}
    shown -= {ROOT}
    ops: list[Op] = []
    if not plan.is_empty():
        answer = await harness.oneshot(
            DREAM_EDIT_PROMPT.format(
                now=now,
                notes=notes,
                plan=plan.render(),
                rules=tree.rules() or "(none)",
                files=_render_files(tree, plan.edits, shown),
                root_max=MEMORY_INDEX_MAX_CHARS,
            ),
            ModelTier.MEDIUM,
            system=DREAM_SYSTEM,
        )
        ops = parse_ops(answer)
    tree.apply(ops, Scope.of(plan))
    tree.expire_context(clock.date())
    return tree.commit({ROOT, *plan.edits, *shown}, notes)


async def _garden(harness: Harness) -> list[str]:
    """One attempt at the gardening step: review the files reviewed longest ago,
    validate the model's ops, write.  The review state changes only once the answer
    was valid and everything it asked for is written.  Returns the names written."""
    tree = MemoryTree(MEMORY_DIR)
    reviewed = _read_review_state()
    picked = pick_for_garden(tree, reviewed)
    if not picked:
        return []
    clock = _now()
    on_map = frozenset(tree.files())
    answer = await harness.oneshot(
        DREAM_GARDEN_PROMPT.format(
            today=clock.strftime("%Y-%m-%d"),
            map=tree.render_map(),
            rules=tree.rules() or "(none)",
            files=_render_files(tree, tuple(picked), set()),
            root_max=MEMORY_INDEX_MAX_CHARS,
        ),
        ModelTier.MEDIUM,
        system=DREAM_SYSTEM,
    )
    tree.apply(parse_ops(answer), Scope(frozenset(picked), append=on_map))
    tree.expire_context(clock.date())
    written = tree.commit({ROOT, *picked}, "")
    stamp = clock.isoformat()
    in_tree = set(tree.files())
    state = {name: at for name, at in reviewed.items() if name in in_tree}
    state.update({name: stamp for name in [*picked, *tree.created]})
    try:
        _write_raw(MEMORY_DIR / REVIEW_STATE, json.dumps(state, indent=2, sort_keys=True) + "\n")
    except OSError:
        # The edits are written; these files are only reviewed again sooner.
        logger.exception("dream: could not record which files were gardened")
    return written


def _read_review_state() -> dict[str, str]:
    """When each file was last gardened; empty when unknown or unreadable."""
    path = MEMORY_DIR / REVIEW_STATE
    try:
        state = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        logger.warning("dream: %s is unreadable, every file counts as never reviewed", path)
        return {}
    if not isinstance(state, dict):
        return {}
    return {k: v for k, v in state.items() if isinstance(k, str) and isinstance(v, str)}


def _now() -> datetime:
    return datetime.now(UTC)


def _parse_day(text: str) -> date | None:
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _list_line(line: str) -> str:
    """A links block line as a list item: "→ x.md: …" becomes "- x.md: …"."""
    stripped = line.strip()
    if stripped.startswith(_OLD_LINK_MARK):
        return "- " + stripped[len(_OLD_LINK_MARK) :].lstrip()
    return line


def _render_files(tree: MemoryTree, edits: tuple[str, ...], parents: set[str]) -> str:
    parts = [
        f'<file name="{name}" parent="{tree.parent[name]}">\n{tree.bodies[name]}\n</file>'
        for name in edits
    ]
    parts += [
        f'<file name="{name}" role="parent, for context only">\n{tree.bodies[name]}\n</file>'
        for name in sorted(parents - set(edits))
    ]
    return "\n\n".join(parts) or "(none: only new files)"


def _block(tag: str, text: str) -> str:
    """The inside of the <tag> block that is the whole answer, whitespace aside."""
    m = re.fullmatch(rf"\s*<{tag}>(.*)</{tag}>\s*", text, re.DOTALL)
    if not m:
        raise DreamError(f"the answer is not one <{tag}> block and nothing else")
    return m.group(1)


def _items(pattern: re.Pattern, text: str) -> list[tuple]:
    """Every match of *pattern* in *text*, which must hold nothing else but whitespace."""
    items, pos = [], 0
    for m in pattern.finditer(text):
        if text[pos : m.start()].strip():
            raise DreamError(f"unexpected text: {text[pos : m.start()].strip()[:80]!r}")
        items.append(m.groups())
        pos = m.end()
    if text[pos:].strip():
        raise DreamError(f"unexpected text: {text[pos:].strip()[:80]!r}")
    return items


def _check_op_text(op: Op) -> None:
    """Raises DreamError when *op*'s text holds a tag of the op format (the model mixed
    up the format) or its summary spans more than one line."""
    for text in (op.text, op.old, op.summary):
        if m := _FORMAT_TAG.search(text):
            raise DreamError(f"{op.kind} on {op.file}: leftover format markup {m.group()!r}")
    summaries = [op.summary, op.text if op.kind == "summary" else ""]
    if any("\n" in s or "\r" in s for s in summaries):
        raise DreamError(f"{op.kind} on {op.file}: the summary is more than one line")


def _attrs(text: str) -> dict[str, str]:
    values, pos = {}, 0
    for m in _ATTR.finditer(text):
        if m.start() != pos or m.group(1) in values:
            raise DreamError(f"malformed attributes: {text!r}")
        values[m.group(1)] = html.unescape(m.group(2))
        pos = m.end()
    if text[pos:].strip():
        raise DreamError(f"malformed attributes: {text!r}")
    return values


def _expect(
    values: dict[str, str], required: set[str], kind: str, optional: set[str] | None = None
) -> None:
    allowed = required | (optional or set())
    if not required <= values.keys() or not values.keys() <= allowed:
        raise DreamError(f"{kind}: needs {sorted(required)}, got {sorted(values)}")


def _read(name: str) -> str:
    path: Path = MEMORY_DIR / name
    return path.read_text().strip() if path.exists() else ""


def _read_raw(path: Path) -> str | None:
    """*path*'s text exactly as on disk, or None when there is no such file."""
    try:
        return path.read_bytes().decode()
    except FileNotFoundError:
        return None


def _stage(folder: Path, name: str, text: str) -> Path:
    """*text* in a new temporary file next to *name*, created exclusively (an existing
    file or symlink there is never written through)."""
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{name}.", suffix=".partial")
    path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode())
        path.chmod(0o644)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _write_raw(path: Path, text: str) -> None:
    """Write through a temporary file, so a session starting meanwhile never reads half."""
    partial = _stage(path.parent, path.name, text)
    try:
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _drop_notes(consumed: str) -> None:
    """Remove the notes a run read, once each, keeping any written while it waited on
    the model (an identical note written later included)."""
    with _NOTES_LOCK:
        done = Counter(consumed.splitlines())
        kept = []
        for line in _read(NOTES).splitlines():
            if done[line]:
                done[line] -= 1
            else:
                kept.append(line)
        _write_raw(MEMORY_DIR / NOTES, "\n".join(kept) + "\n" if kept else "")


def _init(name: str, default: str) -> None:
    path: Path = MEMORY_DIR / name
    if not path.exists():
        path.write_text(default)
