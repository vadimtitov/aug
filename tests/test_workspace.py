"""The workspace: layout, the one-time migration, and the session prompt built from it."""

import shutil
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from aug.core.agents.chat_agent import AugAgent
from aug.core.harness import Address, Message, Sender, TextPart, TurnContext, TurnEnded
from aug.core.harness.langgraph.harness import LangGraphHarness
from aug.core.memory import (
    MEMORY_INDEX_MAX_CHARS,
    Link,
    append_note,
    build_root,
    parse_root,
    run_light_consolidation,
)
from aug.core.run import ISOLATED_CONTEXT_PREFIX
from aug.core.tools.skills import get_skill
from aug.core.workspace import AGENTS_TEMPLATE, init_workspace, session_prompt
from aug.utils.skills import load_skill, write_skill_md

TURN = TurnContext(reply_to=Address(interface="telegram", conversation_id="c"), attended=True)


def _legacy(workspace: Path) -> Path:
    return workspace.parent / "legacy"


def _skill(folder: Path, name: str, description: str = "Does a thing") -> None:
    (folder / name).mkdir(parents=True)
    (folder / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\nBody of {name}.\n"
    )


# ---------------------------------------------------------------------------
# init_workspace
# ---------------------------------------------------------------------------


def test_a_fresh_install_gets_the_template_and_an_index(workspace: Path) -> None:
    init_workspace()

    assert (workspace / "AGENTS.md").read_text() == AGENTS_TEMPLATE.read_text()
    root = (workspace / "memory" / "MEMORY.md").read_text()
    assert root.startswith("## Hard rules\n\n<!-- links -->\n")
    assert "- user.md: " in root
    assert "- context.md: " in root
    assert "notes.md" not in root
    assert (workspace / "memory" / "archive").is_dir()
    assert (workspace / "skills").is_dir()


def test_the_old_memory_and_skills_are_copied_in(workspace: Path) -> None:
    legacy = _legacy(workspace)
    (legacy / "memory").mkdir(parents=True)
    (legacy / "memory" / "user.md").write_text("The user lives in a city.")
    (legacy / "memory" / "reflections-archive-2026-08.md").write_text("old")
    _skill(legacy / "skills", "homelab")

    init_workspace()
    init_workspace()  # an archived file is not copied back in

    assert (workspace / "memory" / "user.md").read_text() == "The user lives in a city."
    archived = workspace / "memory" / "archive" / "reflections-archive-2026-08.md"
    assert archived.read_text() == "old"
    assert not (workspace / "memory" / "reflections-archive-2026-08.md").exists()
    assert list((workspace / "memory" / "archive").glob("reflections*")) == [archived]
    assert (workspace / "skills" / "homelab" / "SKILL.md").exists()
    assert "reflections" not in (workspace / "memory" / "MEMORY.md").read_text()
    assert (legacy / "memory" / "user.md").exists()  # the old folders stay


def test_an_old_memory_md_is_not_taken_for_the_index(workspace: Path) -> None:
    (_legacy(workspace) / "memory").mkdir(parents=True)
    (_legacy(workspace) / "memory" / "memory.md").write_text("## Patterns\nlong unused")

    init_workspace()

    names = [p.name for p in (workspace / "memory").iterdir()]
    assert "memory.md" not in names
    assert "long unused" not in (workspace / "memory" / "MEMORY.md").read_text()


def test_the_old_self_md_becomes_the_persona(workspace: Path) -> None:
    (_legacy(workspace) / "memory").mkdir(parents=True)
    (_legacy(workspace) / "memory" / "self.md").write_text("I am AUG, Vadim's druzhban.\n")

    init_workspace()

    agents = (workspace / "AGENTS.md").read_text()
    assert agents.startswith("# AUG\n\nI am AUG, Vadim's druzhban.\n\n## Replies")
    assert "brilliant friend" not in agents  # the template's persona is replaced
    assert "An empty reply is fine" in agents


def test_running_it_again_overwrites_nothing(workspace: Path) -> None:
    legacy = _legacy(workspace)
    (legacy / "memory").mkdir(parents=True)
    (legacy / "memory" / "user.md").write_text("old fact")
    _skill(legacy / "skills", "homelab", "old description")
    init_workspace()
    (workspace / "AGENTS.md").write_text("edited by the user")
    (workspace / "memory" / "user.md").write_text("written by the dream")
    root = build_root("", [Link.to("user.md", "the dream's index")])
    (workspace / "memory" / "MEMORY.md").write_text(root)
    (workspace / "skills" / "homelab" / "SKILL.md").write_text("edited skill")
    (legacy / "memory" / "user.md").write_text("old fact, changed")

    init_workspace()

    assert (workspace / "AGENTS.md").read_text() == "edited by the user"
    assert (workspace / "memory" / "user.md").read_text() == "written by the dream"
    assert (workspace / "memory" / "MEMORY.md").read_text() == root
    assert (workspace / "skills" / "homelab" / "SKILL.md").read_text() == "edited skill"


def test_copied_skills_name_their_files_by_the_new_path(workspace: Path, monkeypatch) -> None:
    legacy_skills = _legacy(workspace) / "skills"
    _skill(legacy_skills, "tracker")
    (legacy_skills / "tracker" / "scripts").mkdir()
    (legacy_skills / "tracker" / "scripts" / "run.py").write_text(
        f'DATA = "{legacy_skills}/tracker/data.json"\n'
    )
    (legacy_skills / "tracker" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")

    init_workspace()

    script = (workspace / "skills" / "tracker" / "scripts" / "run.py").read_text()
    assert script == f'DATA = "{workspace / "skills"}/tracker/data.json"\n'
    logo = (workspace / "skills" / "tracker" / "logo.png").read_bytes()
    assert logo == b"\x89PNG\r\n\x1a\n\xff\xfe"


def test_a_copy_cut_short_is_retried_on_the_next_start(workspace: Path, monkeypatch) -> None:
    _skill(_legacy(workspace) / "skills", "homelab")
    real_copytree = shutil.copytree

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("aug.core.workspace.shutil.copytree", disk_full)
    init_workspace()  # logs and carries on
    assert not (workspace / "skills" / "homelab").exists()

    monkeypatch.setattr("aug.core.workspace.shutil.copytree", real_copytree)
    init_workspace()
    assert (workspace / "skills" / "homelab" / "SKILL.md").exists()


# ---------------------------------------------------------------------------
# The memory tree migration
# ---------------------------------------------------------------------------

_OLD_INDEX = """\
# Memory index

- user.md: who the user is: job, family, preferences
- context.md: current focus and upcoming events
- self.md: my own identity
- notes.md: raw notes
- reflections.md: weekly reflections
- gardening.md: the allotment, what grows where
"""

_OLD_FILES = {
    "user.md": "Works as a teacher.\n",
    "context.md": "## Upcoming\n- [2026-12-01] Dentist appointment.\n",
    "self.md": "I am a helpful assistant.\n",
    "notes.md": "[2026-11-20 10:00:00 UTC] a note\n",
    "reflections.md": "This week the user asked about plants.\n",
    "reflections-archive-2026-08.md": "An older reflection.\n",
    "gardening.md": "Tomatoes in bed two.\n",
    "recipes.md": "Pancakes.\n",  # a file the old index never listed
}


def _old_layout(workspace: Path) -> Path:
    folder = workspace / "memory"
    (folder / "archive").mkdir(parents=True)
    (folder / "archive" / "reflections.md").write_text("Archived earlier.\n")
    (folder / "MEMORY.md").write_text(_OLD_INDEX)
    for name, text in _OLD_FILES.items():
        (folder / name).write_text(text)
    return folder


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_an_old_memory_layout_becomes_a_tree(workspace: Path) -> None:
    folder = _old_layout(workspace)

    init_workspace()

    rules, hubs = parse_root((folder / "MEMORY.md").read_text())
    assert rules == ""
    assert [link.line for link in hubs] == [
        "- user.md: who the user is: job, family, preferences",
        "- context.md: current focus and upcoming events",
        "- self.md: my own identity",
        "- gardening.md: the allotment, what grows where",
        "- recipes.md: Pancakes.",
    ]
    for name in ("user.md", "context.md", "self.md", "notes.md", "gardening.md", "recipes.md"):
        assert (folder / name).read_text() == _OLD_FILES[name]  # bodies untouched
    archive = folder / "archive"
    assert (archive / "index-before-tree.md").read_text() == _OLD_INDEX  # every old line kept
    assert (archive / "reflections.md").read_text() == "Archived earlier.\n"  # not overwritten
    assert (archive / "reflections-1.md").read_text() == _OLD_FILES["reflections.md"]
    assert (archive / "reflections-archive-2026-08.md").read_text() == "An older reflection.\n"
    assert not list(folder.glob("reflections*"))


def test_the_tree_migration_is_idempotent(workspace: Path) -> None:
    folder = _old_layout(workspace)
    init_workspace()
    after_first = _snapshot(folder)

    init_workspace()

    assert _snapshot(folder) == after_first


async def test_a_migrated_tree_runs_the_dream(workspace: Path) -> None:
    _old_layout(workspace)
    init_workspace()
    reply = (
        '<plan><edit file="recipes.md"/></plan>',
        '<ops><op type="append" file="recipes.md">Waffles.</op>'
        '<op type="summary" file="recipes.md">pancakes and waffles</op></ops>',
    )

    assert await run_light_consolidation(_Dream(*reply)) is True

    assert (workspace / "memory" / "recipes.md").read_text() == "Pancakes.\nWaffles.\n"


# ---------------------------------------------------------------------------
# session_prompt
# ---------------------------------------------------------------------------


def test_the_session_prompt_reads_the_workspace(workspace: Path) -> None:
    init_workspace()
    (workspace / "AGENTS.md").write_text("Be AUG.")
    (workspace / "memory" / "MEMORY.md").write_text("- people.md: Asya, Sasha")
    _skill(workspace / "skills", "tts", "Speak text aloud")

    prompt = session_prompt("telegram")

    assert "Be AUG." in prompt
    assert "- people.md: Asya, Sasha" in prompt
    assert "- tts: Speak text aloud" in prompt
    assert str(workspace / "memory") in prompt


def test_the_memory_index_is_capped(workspace: Path) -> None:
    init_workspace()
    lines = [f"- file{i}.md: " + "x" * 60 for i in range(100)]
    (workspace / "memory" / "MEMORY.md").write_text("\n".join(lines))

    prompt = session_prompt("telegram")

    snapshot = prompt.split("<memory_index>")[1].split("</memory_index>")[0]
    assert len(snapshot) < MEMORY_INDEX_MAX_CHARS + 200  # plus the section's indentation
    assert "file0.md" in snapshot
    assert "file99.md" not in snapshot


def test_notes_never_reach_the_prompt(workspace: Path) -> None:
    init_workspace()
    append_note("the wifi password changed")

    assert "wifi" not in session_prompt("telegram")


class _RecordingLLM:
    """Stands in for the bound model: records each call's messages, replies "ok"."""

    def __init__(self) -> None:
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content="ok")


async def test_the_prompt_is_the_same_on_every_turn_of_a_session(workspace: Path) -> None:
    init_workspace()
    agent = AugAgent(model="test-model")
    llm = _RecordingLLM()
    agent._llm = llm
    harness = LangGraphHarness(agent, MemorySaver())

    await _turn(harness, "first", "ctx-1")
    append_note("a new fact")
    (workspace / "AGENTS.md").write_text("Edited mid-chat.")
    _skill(workspace / "skills", "brand-new")
    await _turn(harness, "second", "ctx-1")
    await _turn(harness, "third", "ctx-2")  # a new session (as after /clear)

    first, second, fresh = (_system(call) for call in llm.calls)
    assert first == second
    assert "Edited mid-chat." not in second
    assert "Edited mid-chat." in fresh
    assert "brand-new" in fresh
    assert await harness.session_prompt("ctx-1", "telegram") == first


async def test_switching_to_an_agent_with_another_prompt_rebuilds_it(workspace: Path) -> None:
    init_workspace()
    checkpointer = MemorySaver()
    describing = AugAgent(model="test-model", vision_description_model="vision-model")
    seeing = AugAgent(model="test-model")
    describing._llm, seeing._llm = _RecordingLLM(), _RecordingLLM()

    await _turn(LangGraphHarness(describing, checkpointer), "first", "ctx")
    await _turn(LangGraphHarness(seeing, checkpointer), "after /version", "ctx")

    assert "describe_image" in _system(describing._llm.calls[0])
    assert "describe_image" not in _system(seeing._llm.calls[0])


async def test_session_prompt_previews_a_session_not_started_yet(workspace: Path) -> None:
    init_workspace()
    harness = LangGraphHarness(AugAgent(model="test-model"), MemorySaver())

    assert await harness.session_prompt("never-used", "telegram") == session_prompt(
        "telegram", context_id="never-used"
    )


async def test_a_turn_names_its_own_context_id_in_the_session_prompt(workspace: Path) -> None:
    init_workspace()
    agent = AugAgent(model="test-model")
    llm = _RecordingLLM()
    agent._llm = llm

    await _turn(LangGraphHarness(agent, MemorySaver()), "hi", "tg-111-1")

    assert "/hooks/push" in _system(llm.calls[0])
    assert _system(llm.calls[0]).count("tg-111-1") == 1


def test_an_isolated_push_session_names_no_push_target(workspace: Path) -> None:
    """An agent_isolated push runs in a throwaway context nothing can deliver to."""
    init_workspace()

    prompt = session_prompt("telegram", context_id=f"{ISOLATED_CONTEXT_PREFIX}0000-fake")

    assert "/hooks/push" not in prompt
    assert ISOLATED_CONTEXT_PREFIX not in prompt
    assert prompt == session_prompt("telegram")


# ---------------------------------------------------------------------------
# The dream writes only memory/
# ---------------------------------------------------------------------------


class _Dream:
    """A harness whose oneshot() answers *plan* to the plan call, *ops* to the edit
    call, and no ops to the gardening call."""

    def __init__(self, plan: str, ops: str) -> None:
        self.plan, self.ops = plan, ops

    async def oneshot(self, prompt, tier=None, *, system=""):
        if "Step 1 of 2" in prompt:
            return self.plan
        return self.ops if "Step 2 of 2" in prompt else "<ops></ops>"


async def test_the_dream_writes_memory_only(workspace: Path) -> None:
    init_workspace()
    append_note("the user got a bike")
    agents_before = (workspace / "AGENTS.md").read_text()
    reply = (
        '<plan><edit file="user.md"/></plan>',
        '<ops><op type="rewrite" file="user.md">Has a bike.</op>'
        '<op type="summary" file="user.md">who the user is: the bike</op></ops>',
    )

    assert await run_light_consolidation(_Dream(*reply)) is True

    assert (workspace / "memory" / "user.md").read_text() == "Has a bike.\n"
    assert (
        "- user.md: who the user is: the bike\n" in (workspace / "memory" / "MEMORY.md").read_text()
    )
    assert (workspace / "AGENTS.md").read_text() == agents_before
    outside = [p for p in workspace.rglob("*") if p.is_file() and "memory" not in p.parts]
    assert outside == [workspace / "AGENTS.md"]


def test_the_session_prompt_holds_the_root_and_says_it_is_a_tree(workspace: Path) -> None:
    init_workspace()

    prompt = session_prompt("telegram")

    snapshot = prompt.split("<memory_index>")[1].split("</memory_index>")[0]
    assert "## Hard rules" in snapshot
    assert "- user.md: " in snapshot
    assert "follow the links blocks" in prompt
    assert "use the note tool" in prompt


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


def test_get_skill_gives_the_skill_folder(workspace: Path) -> None:
    _skill(workspace / "skills", "tts")

    result = get_skill.invoke({"name": "tts"})

    assert result.startswith(f"Skill folder: {(workspace / 'skills' / 'tts').resolve()}\n")
    assert "Body of tts." in result


def test_get_skill_loads_a_listed_skill_with_an_old_style_name(workspace: Path) -> None:
    _skill(workspace / "skills", "home_assistant")

    assert "Body of home_assistant." in get_skill.invoke({"name": "home_assistant"})


def test_get_skill_refuses_a_path_for_a_name(workspace: Path) -> None:
    assert get_skill.invoke({"name": "../../AGENTS"}) == "Skill '../../AGENTS' not found."


def test_rewriting_a_skill_keeps_its_other_frontmatter(workspace: Path) -> None:
    folder = workspace / "skills" / "tts"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: tts\ndescription: old\nlicense: MIT\nallowed-tools: Bash\n---\n\nold body\n"
    )

    write_skill_md(folder, "tts", "new", "new body")

    text = (folder / "SKILL.md").read_text()
    assert "license: MIT" in text
    assert "allowed-tools: Bash" in text
    detail = load_skill("tts", workspace / "skills")
    assert (detail.description, detail.body) == ("new", "new body")


async def _turn(harness: LangGraphHarness, text: str, context_id: str) -> None:
    message = Message(parts=[TextPart(text=text)], sender=Sender(interface="telegram", user_id="1"))
    events = [e async for e in harness.run(message, context_id, TURN)]
    assert isinstance(events[-1], TurnEnded) and events[-1].error is None


def _system(messages: list) -> str:
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[-1], HumanMessage)
    return messages[0].content
