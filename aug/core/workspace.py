"""The agent's workspace: persona, memory, skills and files, shared by every agent version.

    workspace/AGENTS.md          persona and approach; edited by the user (or the agent
                                 when asked), never by the dream
    workspace/memory/            long-term memory, a tree of files the dream writes
    workspace/memory/MEMORY.md   the root: hard rules and links to the hub files
    workspace/memory/archive/    retired memory files, outside the tree
    workspace/skills/<name>/     agentskills.io skills
    workspace/files/             inbox and outbox (aug.utils.storage)

``init_workspace()`` runs at startup.  It creates whatever is missing and, once, copies
the pre-workspace folders (``/app/data/memory``, ``/app/data/skills``) in.  It never
overwrites anything, so running it again changes nothing; the old folders are left
where they are.  Each item is written to a temporary name and renamed into place, so a
copy cut short (a full disk) is retried on the next boot rather than kept half-done, and
one item that fails is logged and skipped rather than stopping the boot.

Memory from before the tree (a flat MEMORY.md index) becomes a tree once: every
top-level file but notes.md becomes a hub under a new root, keeping its line from the
old index as its summary, and the old index itself is kept in ``archive/``.  The
reflection files of the retired weekly dream move to ``archive/``.  Neither step ever
overwrites a file.
"""

import logging
import os
import re
import shutil
from pathlib import Path

from aug.core.memory import (
    ARCHIVE,
    NOTES,
    Link,
    build_root,
    cap_memory_index,
    excerpt,
    init_memory_files,
    is_tree_root,
)
from aug.core.prompts import MEMORY_INDEX_DESCRIPTIONS, build_session_prompt
from aug.core.run import ISOLATED_CONTEXT_PREFIX
from aug.utils.data import AGENTS_MD, DATA_DIR, MEMORY_DIR, MEMORY_INDEX, SKILLS_DIR, WORKSPACE_DIR
from aug.utils.skills import load_skills

logger = logging.getLogger(__name__)

AGENTS_TEMPLATE = Path(__file__).parent / "workspace_template" / "AGENTS.md"

_LEGACY_MEMORY_DIR = DATA_DIR / "memory"
_LEGACY_SKILLS_DIR = DATA_DIR / "skills"
# The template's persona is everything above this heading; a migrated install keeps
# its own persona (the old self.md) in its place.
_PERSONA_END = "\n## "
# Files of the retired weekly dream, moved to archive/.
_REFLECTIONS = re.compile(r"reflections(-archive-.*)?\.md")
# A line of the flat index: "- user.md: who the user is".
_INDEX_LINE = re.compile(r"\s*[-*]\s*`?([^\s:`]+\.md)`?\s*(?::\s*(.*))?")
_OLD_INDEX_ARCHIVED = "index-before-tree.md"


def init_workspace() -> None:
    """Create the workspace, migrating the pre-workspace folders into it once."""
    for folder in (WORKSPACE_DIR, MEMORY_DIR, SKILLS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    _migrate_memory()
    _migrate_skills()
    if not AGENTS_MD.exists():
        _write_new(AGENTS_MD, _initial_agents_md())
    init_memory_files()
    _archive_reflections()
    _migrate_memory_tree()


def session_prompt(
    interface: str,
    *,
    context_id: str = "",
    describes_images: bool = False,
    skills_index: bool = True,
) -> str:
    """The system prompt for a new session, from the workspace as it is now.  Built once
    per session and kept with it, so nothing written later changes a running chat.

    *context_id* is the session's own id, named in the prompt so callbacks can push back
    to it; a throwaway session's (an isolated push) is left out, as nothing can be
    delivered to it.  *skills_index* False leaves the skills index out, for a harness that lists
    the workspace's skills itself."""
    return build_session_prompt(
        workspace=str(WORKSPACE_DIR),
        agents_md=_read(AGENTS_MD),
        interface=interface,
        memory_index=cap_memory_index(_read(MEMORY_INDEX)),
        skills=[(s.name, s.description) for s in load_skills(SKILLS_DIR)],
        describes_images=describes_images,
        skills_index=skills_index,
        context_id="" if context_id.startswith(ISOLATED_CONTEXT_PREFIX) else context_id,
    )


def _migrate_memory() -> None:
    if not _LEGACY_MEMORY_DIR.is_dir():
        return
    for source in sorted(_LEGACY_MEMORY_DIR.glob("*.md")):
        # An old memory.md (long unused) would take MEMORY.md's place on a filesystem
        # that ignores case.
        if source.name.casefold() == MEMORY_INDEX.name.casefold():
            continue
        target = MEMORY_DIR / source.name
        # A file the tree migration archived is not copied back in.
        if not target.exists() and not (MEMORY_DIR / ARCHIVE / source.name).exists():
            _copy_into_place(source, target)


def _archive_reflections() -> None:
    for path in sorted(MEMORY_DIR.glob("*.md")):
        if _REFLECTIONS.fullmatch(path.name):
            target = _free_archive_path(path.name)
            try:
                os.rename(path, target)
                logger.info("workspace: archived %s as %s", path.name, target.name)
            except OSError:
                logger.exception("workspace: could not archive %s", path)


def _migrate_memory_tree() -> None:
    """Turn a flat MEMORY.md index (or none) into the root of a memory tree, once."""
    old = _read(MEMORY_INDEX)
    if is_tree_root(old):
        return
    summaries = {}
    for line in old.splitlines():
        if m := _INDEX_LINE.fullmatch(line):
            summaries.setdefault(m.group(1), (m.group(2) or "").strip())
    on_disk = sorted(
        p.name
        for p in MEMORY_DIR.glob("*.md")
        if p.is_file() and p != MEMORY_INDEX and p.name != NOTES and not p.name.startswith(".")
    )
    hubs = [name for name in summaries if name in on_disk]
    hubs += [name for name in on_disk if name not in summaries]
    links = [
        Link.to(
            name,
            summaries.get(name)
            or MEMORY_INDEX_DESCRIPTIONS.get(name)
            or excerpt(_read(MEMORY_DIR / name)),
        )
        for name in hubs
    ]
    try:
        if old:
            _write_new(_free_archive_path(_OLD_INDEX_ARCHIVED), MEMORY_INDEX.read_text())
        _write_new(MEMORY_INDEX, build_root("", links))
    except OSError:
        logger.exception("workspace: could not build the memory tree, will retry on the next start")


def _free_archive_path(name: str) -> Path:
    """archive/<name>, or archive/<stem>-<n>.md when that is taken: never an existing file."""
    archive = MEMORY_DIR / ARCHIVE
    archive.mkdir(parents=True, exist_ok=True)
    target, stem, n = archive / name, Path(name).stem, 1
    while target.exists():
        target, n = archive / f"{stem}-{n}.md", n + 1
    return target


def _migrate_skills() -> None:
    if not _LEGACY_SKILLS_DIR.is_dir():
        return
    for source in sorted(_LEGACY_SKILLS_DIR.iterdir()):
        target = SKILLS_DIR / source.name
        if source.is_dir() and not target.exists():
            _copy_into_place(source, target)


def _initial_agents_md() -> str:
    """The template, with the old self.md as the persona when there is one."""
    template = AGENTS_TEMPLATE.read_text()
    legacy_self = _LEGACY_MEMORY_DIR / "self.md"
    persona = legacy_self.read_text().strip() if legacy_self.is_file() else ""
    if not persona:
        return template
    title, _, rest = template.partition("\n\n")
    rules = rest[rest.index(_PERSONA_END) + 1 :]
    return f"{title}\n\n{persona}\n\n{rules}"


def _copy_into_place(source: Path, target: Path) -> None:
    """Copy *source* (a file or a skill folder) to *target* through a temporary name,
    pointing any text file's old skills path at the new one."""
    partial = target.with_name(f".{target.name}.partial")
    try:
        if partial.is_dir():
            shutil.rmtree(partial)
        if source.is_dir():
            shutil.copytree(source, partial, symlinks=True)
            for path in partial.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    _repoint_skill_paths(path)
        else:
            shutil.copy2(source, partial)
        os.replace(partial, target)
        logger.info("workspace: copied %s to %s", source, target)
    except OSError:
        logger.exception("workspace: could not copy %s, will retry on the next start", source)


def _repoint_skill_paths(path: Path) -> None:
    """Skills written before the workspace name their own files by the old path."""
    try:
        text = path.read_text()
    except (UnicodeDecodeError, OSError):
        return  # not text
    old, new = f"{_LEGACY_SKILLS_DIR}/", f"{SKILLS_DIR}/"
    if old in text:
        path.write_text(text.replace(old, new))


def _write_new(path: Path, text: str) -> None:
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text)
    os.replace(partial, path)
    logger.info("workspace: wrote %s", path)


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return ""
