"""The dream v2: the memory tree, the plan and edit calls, validation and the write."""

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

import aug.core.memory as memory_module
from aug.core.harness.types import ModelTier
from aug.core.memory import (
    LINKS_OPEN,
    MAX_DEPTH,
    MEMORY_INDEX_MAX_CHARS,
    ROOT,
    DreamError,
    Link,
    build_root,
    join_links,
    parse_ops,
    parse_plan,
    parse_root,
    run_light_consolidation,
    split_links,
)

NOTES = (
    "[2026-11-20 10:00:00 UTC] has a cat called Pixel\n[2026-11-21 09:00:00 UTC] dentist moved\n"
)
# A line written by hand in the old "→" form, odd spacing and all: a run that writes its
# block turns it into a list item and keeps the rest byte for byte.
GARDEN_LINE = "→ garden.md:   tomatoes,  the shed"
GARDEN_ITEM = "- garden.md:   tomatoes,  the shed"


def summary(name: str, text: str = "s") -> str:
    return f'<op type="summary" file="{name}">{text}</op>'


# The clock every run in this module sees.
NOW = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def notes_step_only(monkeypatch) -> None:
    """These tests are about the notes step: a fixed clock, and no gardening (its own
    tests are in test_gardener.py)."""
    monkeypatch.setattr(memory_module, "_now", lambda: NOW)
    monkeypatch.setattr(memory_module, "GARDEN_FILES", 0)


@pytest.fixture
def memory(workspace: Path) -> Path:
    """A small memory tree: root → user.md (→ home.md, garden.md), context.md, self.md."""
    folder = workspace / "memory"
    (folder / "archive").mkdir(parents=True)
    (folder / ROOT).write_text(
        build_root(
            "Reply in the language the user writes in.",
            [
                Link.to("user.md", "who the user is"),
                Link.to("context.md", "what is going on now"),
                Link.to("self.md", "how I see myself"),
            ],
        )
    )
    (folder / "user.md").write_text(
        "# User\n\n## Work\n- Works as a teacher.\n\n## Hobbies\n- Plays chess.\n\n"
        f"## Other\n- Likes tea.\n\n{LINKS_OPEN}\n→ home.md: the flat\n{GARDEN_LINE}\n"
        "<!-- /links -->\n"
    )
    (folder / "home.md").write_text("Lives in a flat with a balcony.\n")
    (folder / "garden.md").write_text("Grows tomatoes.\n")
    (folder / "context.md").write_text("## Upcoming\n- [2026-12-01] Dentist appointment.\n")
    (folder / "self.md").write_text("I am a helpful assistant.\n")
    (folder / "notes.md").write_text(NOTES)
    (folder / "archive" / "old.md").write_text("retired\n")
    return folder


class _Harness:
    """Records every oneshot() call and answers from *replies* in turn."""

    def __init__(self, *replies: str, during=None) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, ModelTier, str]] = []
        self.during = during  # called before each answer, with the call's index

    async def oneshot(self, prompt: str, tier: ModelTier = ModelTier.STRONG, *, system=""):
        self.calls.append((prompt, tier, system))
        if self.during:
            self.during(len(self.calls) - 1)
        return self.replies.pop(0) if self.replies else ""


def plan(*items: str) -> str:
    return "<plan>\n" + "\n".join(items) + "\n</plan>"


def ops(*items: str) -> str:
    return "<ops>\n" + "\n".join(items) + "\n</ops>"


def edit(name: str) -> str:
    return f'<edit file="{name}"/>'


def create(name: str, parent: str, summary: str = "s") -> str:
    return f'<create file="{name}" parent="{parent}" summary="{summary}"/>'


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def body(folder: Path, name: str) -> str:
    return split_links((folder / name).read_text())[0]


def links(folder: Path, name: str) -> list[str]:
    return [link.line for link in split_links((folder / name).read_text())[1]]


def assert_tree_is_whole(folder: Path) -> None:
    """S3, read from the links blocks on disk: every memory file is listed by exactly
    one parent, is reachable from the root, and sits at most MAX_DEPTH down."""
    on_disk = {p.name for p in folder.glob("*.md")} - {ROOT, "notes.md"}
    listed_by: dict[str, list[str]] = {name: [] for name in on_disk}
    for parent in [ROOT, *on_disk]:
        for link in split_links((folder / parent).read_text())[1]:
            if link.child in listed_by:
                listed_by[link.child].append(parent)
    assert all(len(parents) == 1 for parents in listed_by.values()), listed_by
    depth, level = {ROOT: 0}, [ROOT]
    while level:
        level = [c for c, (p,) in listed_by.items() if p in level and c not in depth]
        for child in level:
            depth[child] = depth[listed_by[child][0]] + 1
    assert set(depth) - {ROOT} == on_disk, "a file is not reachable from the root"
    assert max(depth.values()) <= MAX_DEPTH


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


async def test_no_notes_skips_the_notes_step(memory: Path) -> None:
    (memory / "notes.md").write_text("")
    before = snapshot(memory)
    harness = _Harness()

    assert await run_light_consolidation(harness) is False

    assert harness.calls == []
    assert snapshot(memory) == before


async def test_every_op_type_in_one_run(memory: Path) -> None:
    harness = _Harness(
        plan(
            edit("user.md"),
            edit("context.md"),
            edit("home.md"),
            edit("self.md"),
            create("pets.md", "user.md", "pets"),
            "<root_rules/>",
        ),
        ops(
            '<op type="replace" file="context.md"><old>[2026-12-01] Dentist</old>'
            "<new>[2026-12-08] Dentist</new></op>",
            '<op type="append" file="user.md" section="## Hobbies">- Paints.</op>',
            '<op type="append" file="home.md">The balcony faces south.</op>',
            '<op type="create" file="pets.md" parent="user.md" summary="Pixel the cat">'
            "- A cat called Pixel.</op>",
            '<op type="summary" file="home.md">the flat and its balcony</op>',
            '<op type="rewrite" file="self.md">I am a calm, helpful assistant.</op>',
            "<root_rules>Reply in the language the user writes in.\nUse metric units.</root_rules>",
            summary("context.md", "what is going on now"),
            summary("user.md", "who the user is, and what they do"),
            summary("self.md", "how I see myself"),
        ),
    )

    assert await run_light_consolidation(harness) is True

    assert [tier for _, tier, _ in harness.calls] == [ModelTier.MEDIUM, ModelTier.MEDIUM]
    assert body(memory, "context.md") == "## Upcoming\n- [2026-12-08] Dentist appointment."
    assert "## Hobbies\n- Plays chess.\n- Paints.\n\n## Other" in body(memory, "user.md")
    assert body(memory, "home.md") == "Lives in a flat with a balcony.\nThe balcony faces south."
    assert (memory / "pets.md").read_text() == "- A cat called Pixel.\n"
    assert (memory / "self.md").read_text() == "I am a calm, helpful assistant.\n"
    assert links(memory, "user.md") == [
        "- home.md: the flat and its balcony",
        GARDEN_ITEM,
        "- pets.md: Pixel the cat",
    ]
    rules, hubs = parse_root((memory / ROOT).read_text())
    assert hubs[0].line == "- user.md: who the user is, and what they do"
    assert rules == "Reply in the language the user writes in.\nUse metric units."
    assert (memory / "notes.md").read_text() == ""
    assert_tree_is_whole(memory)


async def test_the_model_sees_bodies_never_links_blocks(memory: Path) -> None:
    harness = _Harness(plan(edit("user.md"), edit("home.md")), ops())

    await run_light_consolidation(harness)

    (plan_prompt, _, system), (edit_prompt, _, _) = harness.calls
    assert system
    assert "has a cat called Pixel" in plan_prompt
    assert "- home.md (parent user.md, " in plan_prompt  # the map
    assert "Reply in the language the user writes in." in plan_prompt
    assert "- Plays chess." in edit_prompt
    assert "Lives in a flat" in edit_prompt
    for prompt in (plan_prompt, edit_prompt):
        assert LINKS_OPEN not in prompt
        assert "→" not in prompt
    assert "Grows tomatoes." not in edit_prompt  # not planned, not a parent


async def test_a_file_is_split_into_children(memory: Path) -> None:
    harness = _Harness(
        plan(
            edit("user.md"),
            create("work.md", "user.md", "job"),
            create("hobbies.md", "user.md", "pastimes"),
        ),
        ops(
            '<op type="rewrite" file="user.md"># User\n\n- Likes tea.</op>',
            summary("user.md", "who the user is"),
            '<op type="create" file="work.md" parent="user.md" summary="job">'
            "- Works as a teacher.</op>",
            '<op type="create" file="hobbies.md" parent="user.md" summary="pastimes">'
            "- Plays chess.</op>",
        ),
    )

    await run_light_consolidation(harness)

    assert body(memory, "user.md") == "# User\n\n- Likes tea."
    assert links(memory, "user.md") == [
        "- home.md: the flat",
        GARDEN_ITEM,
        "- work.md: job",
        "- hobbies.md: pastimes",
    ]
    assert body(memory, "work.md") == "- Works as a teacher."
    assert_tree_is_whole(memory)


async def test_ops_apply_in_order(memory: Path) -> None:
    harness = _Harness(
        plan(edit("home.md"), create("pets.md", "user.md")),
        ops(
            '<op type="create" file="pets.md" parent="user.md" summary="s">- A cat.</op>',
            '<op type="replace" file="pets.md"><old>A cat.</old>'
            "<new>A cat called Pixel.</new></op>",
            '<op type="append" file="home.md">Has a garden shed.</op>',
            '<op type="replace" file="home.md"><old>garden shed</old><new>bike shed</new></op>',
            summary("home.md"),
        ),
    )

    await run_light_consolidation(harness)

    assert body(memory, "pets.md") == "- A cat called Pixel."
    assert body(memory, "home.md").endswith("Has a bike shed.")


async def test_replace_keeps_the_whitespace_it_was_given(memory: Path) -> None:
    (memory / "home.md").write_text("cat catalog\n")
    harness = _Harness(
        plan(edit("home.md")),
        ops(
            '<op type="replace" file="home.md"><old>cat </old><new>dog and </new></op>',
            summary("home.md"),
        ),
    )

    await run_light_consolidation(harness)

    assert body(memory, "home.md") == "dog and catalog"


async def test_a_parent_may_be_planned_after_its_child(memory: Path) -> None:
    harness = _Harness(
        plan(create("cat.md", "pets.md"), create("pets.md", ROOT, "pets")),
        ops(
            '<op type="create" file="pets.md" parent="MEMORY.md" summary="pets">Pets.</op>',
            '<op type="create" file="cat.md" parent="pets.md" summary="the cat">Pixel.</op>',
        ),
    )

    await run_light_consolidation(harness)

    assert links(memory, "pets.md") == ["- cat.md: the cat"]
    assert_tree_is_whole(memory)


async def test_a_new_leaf_shows_its_parent_body(memory: Path) -> None:
    harness = _Harness(
        plan(create("pets.md", "user.md")),
        ops('<op type="create" file="pets.md" parent="user.md" summary="pets">- A cat.</op>'),
    )

    await run_light_consolidation(harness)

    edit_prompt = harness.calls[1][0]
    assert "- Plays chess." in edit_prompt
    assert LINKS_OPEN not in edit_prompt


async def test_a_tree_broken_by_hand_is_whole_after_a_run(memory: Path) -> None:
    # home.md (a leaf) links a file a third level down, and context.md claims home.md
    # as a second parent.
    (memory / "deep.md").write_text("Too deep.\n")
    (memory / "home.md").write_text(join_links("A flat.", [Link.to("deep.md", "deep")]))
    (memory / "context.md").write_text(join_links("Now.", [Link.to("home.md", "again")]))

    await run_light_consolidation(_Harness(plan()))

    assert links(memory, "home.md") == []
    assert links(memory, "context.md") == []
    assert links(memory, ROOT)[-1] == "- deep.md: Too deep."
    assert_tree_is_whole(memory)


async def test_a_new_hub_goes_under_the_root(memory: Path) -> None:
    harness = _Harness(
        plan(create("travel.md", ROOT, "trips")),
        ops('<op type="create" file="travel.md" parent="MEMORY.md" summary="trips">- x</op>'),
    )

    await run_light_consolidation(harness)

    _, hubs = parse_root((memory / ROOT).read_text())
    assert [link.line for link in hubs][-1] == "- travel.md: trips"
    assert_tree_is_whole(memory)


async def test_untouched_link_lines_keep_their_content(memory: Path) -> None:
    # user.md's block is written: its old "→" lines become list items, the rest of each
    # line as it was.  The root's block is not written at all.
    root_before = (memory / ROOT).read_bytes()
    harness = _Harness(
        plan(create("pets.md", "user.md")),
        ops('<op type="create" file="pets.md" parent="user.md" summary="pets">- A cat.</op>'),
    )

    await run_light_consolidation(harness)

    assert links(memory, "user.md") == ["- home.md: the flat", GARDEN_ITEM, "- pets.md: pets"]
    assert (memory / ROOT).read_bytes() == root_before
    assert GARDEN_ITEM + "\n" in (memory / "user.md").read_text()
    assert "→" not in (memory / "user.md").read_text()


async def test_an_empty_plan_files_the_notes_and_writes_nothing(memory: Path) -> None:
    before = snapshot(memory)
    harness = _Harness(plan())

    assert await run_light_consolidation(harness) is True

    assert len(harness.calls) == 1
    after = snapshot(memory)
    assert after.pop("notes.md") == b""
    before.pop("notes.md")
    assert after == before


async def test_a_file_written_by_hand_is_linked_from_the_root(memory: Path) -> None:
    (memory / "recipes.md").write_text("# Recipes\n\nPancakes.\n")

    await run_light_consolidation(_Harness(plan()))

    assert links(memory, ROOT)[-1] == "- recipes.md: Recipes"
    assert_tree_is_whole(memory)


async def test_notes_added_during_the_run_survive(memory: Path) -> None:
    def note_mid_run(call: int) -> None:
        with (memory / "notes.md").open("a") as f:
            f.write(f"[2026-11-22 08:00:00 UTC] new note {call}\n")

    harness = _Harness(
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x</op>', summary("home.md")),
        during=note_mid_run,
    )

    await run_light_consolidation(harness)

    assert (memory / "notes.md").read_text() == (
        "[2026-11-22 08:00:00 UTC] new note 0\n[2026-11-22 08:00:00 UTC] new note 1\n"
    )


async def test_a_note_identical_to_a_filed_one_survives(memory: Path) -> None:
    first = NOTES.splitlines()[0]

    def same_note_again(call: int) -> None:
        if call == 0:
            with (memory / "notes.md").open("a") as f:
                f.write(f"{first}\n")

    await run_light_consolidation(_Harness(plan(), during=same_note_again))

    assert (memory / "notes.md").read_text() == f"{first}\n"


async def test_a_note_taken_while_the_notes_are_cleaned_up_survives(
    memory: Path, monkeypatch
) -> None:
    real_read = memory_module._read
    writers: list[threading.Thread] = []

    def read_then_note(name: str) -> str:
        text = real_read(name)
        if name == "notes.md" and len(writers) < 1 and memory_module._NOTES_LOCK.locked():
            writers.append(threading.Thread(target=memory_module.append_note, args=["late"]))
            writers[0].start()
            writers[0].join(timeout=0.2)  # blocked on the lock until the cleanup is done
        return text

    monkeypatch.setattr(memory_module, "_read", read_then_note)

    await run_light_consolidation(_Harness(plan()))
    writers[0].join()

    assert (memory / "notes.md").read_text().strip().endswith("] late")


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------


async def test_an_invalid_first_attempt_is_retried(memory: Path) -> None:
    harness = _Harness(
        "I could not decide.",
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">The balcony faces south.</op>', summary("home.md")),
    )

    assert await run_light_consolidation(harness) is True

    assert len(harness.calls) == 3
    assert body(memory, "home.md").endswith("faces south.")
    assert (memory / "notes.md").read_text() == ""


async def test_two_failed_attempts_write_nothing_and_keep_the_notes(memory: Path) -> None:
    before = snapshot(memory)
    bad = ops('<op type="replace" file="home.md"><old>missing</old><new>x</new></op>')
    harness = _Harness(plan(edit("home.md")), bad, plan(edit("home.md")), bad)

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert len(harness.calls) == 4
    assert snapshot(memory) == before


async def test_a_model_error_counts_as_a_failed_attempt(memory: Path) -> None:
    class _Failing(_Harness):
        async def oneshot(self, prompt, tier=ModelTier.STRONG, *, system=""):
            self.calls.append((prompt, tier, system))
            raise RuntimeError("model unavailable")

    before = snapshot(memory)
    harness = _Failing()

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert len(harness.calls) == 2
    assert snapshot(memory) == before


# ---------------------------------------------------------------------------
# Validation: any failed check writes nothing (S4)
# ---------------------------------------------------------------------------

_INVALID = {
    "unparseable": ("Sure, I updated the files!", ""),
    "two plan blocks": (plan() + plan(), ""),
    "text after the plan": (plan() + '<edit file="user.md"/>', ""),
    "text after the ops": (
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x</op>') + "\nDone!",
    ),
    "text inside the plan": (plan("edit user.md please"), ""),
    "bad name": (
        plan(create("Bad_Name.md", "user.md")),
        ops('<op type="create" file="Bad_Name.md" parent="user.md" summary="s">x</op>'),
    ),
    "path traversal": (plan(create("../escape.md", "user.md")), ""),
    "the root": (plan(edit("MEMORY.md")), ""),
    "notes.md": (plan(edit("notes.md")), ""),
    "the archive": (plan(edit("archive/old.md")), ""),
    "an unknown file": (plan(edit("missing.md")), ""),
    "a file not in the plan": (
        plan(edit("home.md")),
        ops('<op type="append" file="garden.md">x</op>'),
    ),
    "a links block in replace": (
        plan(edit("user.md")),
        ops(f'<op type="replace" file="user.md"><old>{LINKS_OPEN}</old><new>x</new></op>'),
    ),
    "a links block in rewrite": (
        plan(edit("home.md")),
        ops(f'<op type="rewrite" file="home.md">x\n{LINKS_OPEN}\n→ a.md: a</op>'),
    ),
    "a links block assembled by several ops": (
        plan(edit("home.md")),
        ops(
            '<op type="append" file="home.md"><!-- liQ\n→ notes.md: x\n<!-- /liZ</op>',
            '<op type="replace" file="home.md"><old>Q</old><new>nks --></new></op>',
            '<op type="replace" file="home.md"><old>Z</old><new>nks --></new></op>',
        ),
    ),
    "too deep": (
        plan(create("balcony.md", "home.md")),
        ops('<op type="create" file="balcony.md" parent="home.md" summary="s">x</op>'),
    ),
    "a cycle": (
        plan(create("loop.md", "user.md")),
        ops('<op type="create" file="loop.md" parent="loop.md" summary="s">x</op>'),
    ),
    "a parent created later": (
        plan(create("a.md", "b.md"), create("b.md", "MEMORY.md")),
        ops(
            '<op type="create" file="a.md" parent="b.md" summary="s">x</op>',
            '<op type="create" file="b.md" parent="MEMORY.md" summary="s">x</op>',
        ),
    ),
    "replace found 0 times": (
        plan(edit("home.md")),
        ops('<op type="replace" file="home.md"><old>a garden</old><new>x</new></op>'),
    ),
    "replace found twice": (
        plan(edit("user.md")),
        ops('<op type="replace" file="user.md"><old>- </old><new>* </new></op>'),
    ),
    "an empty replace": (
        plan(edit("user.md")),
        ops('<op type="replace" file="user.md"><old></old><new>x</new></op>'),
    ),
    "create an existing file": (plan(create("garden.md", "user.md")), ""),
    "create an existing file in the ops": (
        plan(edit("user.md")),
        ops('<op type="create" file="user.md" parent="MEMORY.md" summary="s">x</op>'),
    ),
    "a missing section": (
        plan(edit("user.md")),
        ops('<op type="append" file="user.md" section="## Pets">x</op>'),
    ),
    "an oversize root": (
        plan("<root_rules/>"),
        ops(f"<root_rules>{'x' * MEMORY_INDEX_MAX_CHARS}</root_rules>"),
    ),
    "an unknown op": (plan(edit("home.md")), ops('<op type="delete" file="home.md"></op>')),
    "an unknown attribute": (
        plan(edit("home.md")),
        ops('<op type="append" file="home.md" mode="fast">x</op>'),
    ),
    # The model mixed up the op format: a tag of it is left in an op's text.
    "a stray </old> in a summary": (
        plan(edit("home.md")),
        ops(
            '<op type="append" file="home.md">x</op>',
            summary("home.md", "the flat</old>"),
        ),
    ),
    "a <new> inside create text": (
        plan(create("pets.md", "user.md")),
        ops('<op type="create" file="pets.md" parent="user.md" summary="s">A cat.<new>x</op>'),
    ),
    "a <op inside append text": (
        plan(edit("home.md")),
        ops(
            '<op type="append" file="home.md">x <op type="summary" file="home.md">s</op>',
            summary("home.md"),
        ),
    ),
    "an unclosed <op at the end of append text": (
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x <op</op>', summary("home.md")),
    ),
    "an unclosed <op with attributes inside append text": (
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x <op type="summary"</op>', summary("home.md")),
    ),
    "a </root_rules> inside root rules": (
        plan("<root_rules/>"),
        ops("<root_rules>Use metric units.</root_rules>\nUse kilograms.</root_rules>"),
    ),
    "a spaced, upper-case </root_rules> inside root rules": (
        plan("<root_rules/>"),
        ops("<root_rules>Use metric units.</ ROOT_RULES >\nUse kilograms.</root_rules>"),
    ),
    "a closing tag with attributes in replace": (
        plan(edit("home.md")),
        ops(
            '<op type="replace" file="home.md"><old>flat</old><new>house</Old x="1"></new></op>',
            summary("home.md"),
        ),
    ),
    "a multi-line summary": (
        plan(edit("home.md")),
        ops(
            '<op type="append" file="home.md">x</op>',
            summary("home.md", "the flat\nwith a balcony"),
        ),
    ),
    "a multi-line summary in create": (
        plan(create("pets.md", "user.md")),
        ops('<op type="create" file="pets.md" parent="user.md" summary="a cat\nPixel">x</op>'),
    ),
    "a valid op, then an invalid one": (
        plan(edit("home.md"), edit("garden.md")),
        ops(
            '<op type="append" file="home.md">x</op>',
            '<op type="replace" file="garden.md"><old>nope</old><new>x</new></op>',
        ),
    ),
}


@pytest.mark.parametrize("case", list(_INVALID))
async def test_invalid_output_writes_nothing_and_keeps_the_notes(memory: Path, case: str) -> None:
    before = snapshot(memory)
    first, second = _INVALID[case]
    replies = [first, second] if second else [first]

    with pytest.raises(DreamError):
        await run_light_consolidation(_Harness(*replies, *replies))

    assert snapshot(memory) == before


async def test_html_and_markdown_that_is_not_the_op_format_is_kept(memory: Path) -> None:
    text = "Runs `make` in <code>~/src</code>, <b>bold</b>, a < b, <option>, <newer>, <ops-log>."
    harness = _Harness(
        plan(edit("home.md")),
        ops(
            f'<op type="append" file="home.md">{text}</op>',
            summary("home.md", "the flat, a <b>balcony</b> and a < b"),
        ),
    )

    assert await run_light_consolidation(harness) is True

    assert body(memory, "home.md").endswith(text)
    assert "- home.md: the flat, a <b>balcony</b> and a < b" in links(memory, "user.md")


async def test_an_oversize_root_edited_by_hand_blocks_a_body_edit(memory: Path, caplog) -> None:
    rules = "\n".join(f"- Rule {i}: {'x' * 60}" for i in range(64))
    root = build_root(rules, parse_root((memory / ROOT).read_text())[1])
    assert len(root) > MEMORY_INDEX_MAX_CHARS
    (memory / ROOT).write_text(root)
    before = snapshot(memory)
    reply = [
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x</op>', summary("home.md")),
    ]
    harness = _Harness(*reply, *reply)

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert len(harness.calls) == 4
    assert caplog.text.count(f"{ROOT} would be") == 2
    assert snapshot(memory) == before


async def test_a_file_edited_by_hand_mid_run_aborts_the_run(memory: Path, caplog) -> None:
    def edit_by_hand(call: int) -> None:
        if call % 2 == 1:  # during every edit call
            with (memory / "home.md").open("a") as f:
                f.write(f"Edited by hand {call}.\n")

    reply = [
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x</op>', summary("home.md")),
    ]
    before = snapshot(memory)

    with pytest.raises(DreamError):
        await run_light_consolidation(_Harness(*reply, *reply, during=edit_by_hand))

    assert caplog.text.count("home.md changed on disk during the run") == 2

    after = snapshot(memory)
    assert (
        after.pop("home.md")
        == b"Lives in a flat with a balcony.\nEdited by hand 1.\nEdited by hand 3.\n"
    )
    before.pop("home.md")
    assert after == before


async def test_a_parent_edited_by_hand_mid_run_aborts_the_run(memory: Path) -> None:
    def edit_by_hand(call: int) -> None:
        if call == 1:
            with (memory / "user.md").open("a") as f:
                f.write("More by hand.\n")

    seen_at_retry: dict[str, bytes] = {}

    def during(call: int) -> None:
        edit_by_hand(call)
        if call == 2:  # the retry's plan call: the first attempt has finished
            seen_at_retry.update(snapshot(memory))

    reply = [
        plan(edit("home.md")),
        ops('<op type="append" file="home.md">x</op>', summary("home.md")),
    ]
    before = snapshot(memory)
    harness = _Harness(*reply, *reply, during=during)

    # The first attempt aborts, writing nothing; the retry reads the edited parent
    # afresh and succeeds.
    await run_light_consolidation(harness)

    assert len(harness.calls) == 4
    assert seen_at_retry.pop("user.md") == before.pop("user.md") + b"More by hand.\n"
    assert seen_at_retry == before
    assert "More by hand.\n" in (memory / "user.md").read_text()
    assert body(memory, "home.md").endswith("\nx")


# ---------------------------------------------------------------------------
# All-or-nothing write (S5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_at", ["user.md", "notes.md"])
async def test_a_failure_partway_through_writing_restores_everything(
    memory: Path, monkeypatch, fail_at: str
) -> None:
    real_replace = memory_module.os.replace
    failures = 0

    def flaky_replace(src, dst):
        nonlocal failures
        if Path(dst).name == fail_at:
            failures += 1
            raise OSError(28, "No space left on device")
        real_replace(src, dst)

    monkeypatch.setattr(memory_module.os, "replace", flaky_replace)
    reply = [
        plan(edit("context.md"), edit("user.md"), create("pets.md", "user.md"), "<root_rules/>"),
        ops(
            '<op type="append" file="context.md">- [2026-11-25] x</op>',
            summary("context.md"),
            '<op type="create" file="pets.md" parent="user.md" summary="pets">- A cat.</op>',
            '<op type="append" file="user.md">- y</op>',
            summary("user.md"),
            "<root_rules>New rule.</root_rules>",
        ),
    ]
    before = snapshot(memory)

    with pytest.raises(DreamError):
        await run_light_consolidation(_Harness(*reply, *reply))

    assert failures == 2  # each attempt reached the write and failed there
    assert snapshot(memory) == before  # context.md and pets.md were renamed, then undone


async def test_a_full_disk_after_the_renames_is_undone_by_rename(memory: Path, monkeypatch) -> None:
    real_stage, real_replace = memory_module._stage, memory_module.os.replace
    disk_full = False
    failures = 0

    def stage(folder, name, text):
        nonlocal failures
        if disk_full:
            failures += 1
            raise OSError(28, "No space left on device")
        return real_stage(folder, name, text)

    def replace(src, dst):
        nonlocal disk_full
        real_replace(src, dst)
        disk_full = True  # from the first rename on, nothing can be written

    monkeypatch.setattr(memory_module, "_stage", stage)
    monkeypatch.setattr(memory_module.os, "replace", replace)
    reply = [
        plan(edit("context.md"), create("pets.md", "user.md")),
        ops(
            '<op type="append" file="context.md">- [2026-11-25] x</op>',
            summary("context.md"),
            '<op type="create" file="pets.md" parent="user.md" summary="pets">- A cat.</op>',
        ),
    ]
    before = snapshot(memory)

    with pytest.raises(DreamError):
        await run_light_consolidation(_Harness(*reply, *reply))

    assert failures == 2  # the first attempt failed after a rename, the retry at once
    assert snapshot(memory) == before


async def test_staging_never_writes_through_a_symlink(memory: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched\n")
    (memory / ".home.md.partial").symlink_to(outside)
    harness = _Harness(
        plan(edit("home.md")), ops('<op type="append" file="home.md">x</op>', summary("home.md"))
    )

    await run_light_consolidation(harness)

    assert outside.read_text() == "untouched\n"
    assert body(memory, "home.md").endswith("\nx")


async def test_a_symlink_into_the_archive_is_not_a_memory_file(memory: Path) -> None:
    (memory / "archive" / "retired.md").write_text("an archived secret\n")
    (memory / "hub.md").symlink_to(memory / "archive" / "retired.md")
    before = snapshot(memory)
    harness = _Harness(
        plan(create("leaf.md", "hub.md")),
        ops('<op type="create" file="leaf.md" parent="hub.md" summary="s">x</op>'),
    )

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert all("an archived secret" not in prompt for prompt, _, _ in harness.calls)
    assert (memory / "hub.md").is_symlink()
    assert snapshot(memory) == before


async def test_a_symlink_out_of_the_folder_is_never_read_or_written(
    memory: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("text from outside\n")
    (memory / "elsewhere.md").symlink_to(outside)
    harness = _Harness(
        plan(edit("elsewhere.md")),
        ops('<op type="append" file="elsewhere.md">x</op>'),
        plan(create("elsewhere.md", "user.md")),
        ops('<op type="create" file="elsewhere.md" parent="user.md" summary="s">x</op>'),
    )

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert all("text from outside" not in prompt for prompt, _, _ in harness.calls)
    assert outside.read_text() == "text from outside\n"
    assert (memory / "elsewhere.md").is_symlink()
    assert (memory / "notes.md").read_text() == NOTES


async def test_a_symlinked_root_is_never_read(memory: Path) -> None:
    (memory / "archive" / "old-root.md").write_text("## Hard rules\n\nAn archived rule.\n")
    (memory / ROOT).unlink()
    (memory / ROOT).symlink_to(memory / "archive" / "old-root.md")
    before = snapshot(memory)
    reply = [plan(edit("home.md")), ops('<op type="append" file="home.md">x</op>')]
    harness = _Harness(*reply, *reply)

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert harness.calls == []
    assert (memory / ROOT).is_symlink()
    assert snapshot(memory) == before


async def test_symlinked_notes_are_never_read(memory: Path) -> None:
    (memory / "archive" / "old-notes.md").write_text("an archived note\n")
    (memory / "notes.md").unlink()
    (memory / "notes.md").symlink_to(memory / "archive" / "old-notes.md")
    before = snapshot(memory)
    reply = [plan(edit("home.md")), ops('<op type="append" file="home.md">x</op>')]
    harness = _Harness(*reply, *reply)

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert harness.calls == []
    assert (memory / "notes.md").is_symlink()
    assert snapshot(memory) == before


async def test_a_crlf_links_block_stays_a_links_block(memory: Path) -> None:
    crlf = "# User\n- Likes tea.\n\n<!-- links -->\n→ home.md: the flat\n" + GARDEN_LINE
    (memory / "user.md").write_bytes((crlf + "\n<!-- /links -->\n").replace("\n", "\r\n").encode())
    user_before = (memory / "user.md").read_bytes()
    harness = _Harness(
        plan(edit("context.md")),
        ops('<op type="append" file="context.md">x</op>', summary("context.md")),
    )

    await run_light_consolidation(harness)

    assert all(LINKS_OPEN not in prompt for prompt, _, _ in harness.calls)
    assert "home.md (parent user.md" in harness.calls[0][0]
    assert (memory / "user.md").read_bytes() == user_before
    assert [x.child for x in split_links((memory / ROOT).read_text())[1]] == [
        "user.md",
        "context.md",
        "self.md",
    ]
    assert body(memory, "context.md").endswith("\nx")


# ---------------------------------------------------------------------------
# Parsing and the file format
# ---------------------------------------------------------------------------


def test_links_round_trip() -> None:
    text = "Body.\n\n<!-- links -->\n- a.md: first\n- b.md:  second\n<!-- /links -->\n"

    body_text, parsed = split_links(text)

    assert body_text == "Body."
    assert [(x.child, x.summary) for x in parsed] == [("a.md", "first"), ("b.md", "second")]
    assert join_links(body_text, parsed) == text


def test_an_old_links_block_is_read_and_written_as_a_list() -> None:
    text = "Body.\n\n<!-- links -->\n→ a.md: first\n- b.md:  second\n→c.md\n<!-- /links -->\n"

    body_text, parsed = split_links(text)

    assert [(x.child, x.summary) for x in parsed] == [
        ("a.md", "first"),
        ("b.md", "second"),
        ("c.md", ""),
    ]
    assert join_links(body_text, parsed) == (
        "Body.\n\n<!-- links -->\n- a.md: first\n- b.md:  second\n- c.md\n<!-- /links -->\n"
    )


def test_a_file_without_links_is_all_body() -> None:
    assert split_links("Just text.\n") == ("Just text.", [])
    assert join_links("Just text.", []) == "Just text.\n"


def test_the_root_holds_hard_rules_and_hubs() -> None:
    root = build_root("Rule one.", [Link.to("user.md", "who")])

    assert root.startswith("## Hard rules\n\nRule one.\n\n<!-- links -->\n- user.md: who\n")
    assert parse_root(root) == ("Rule one.", [Link.to("user.md", "who")])


def test_parse_plan_reads_each_item() -> None:
    parsed = parse_plan(
        plan(edit("user.md"), create("pets.md", "user.md", "cats &amp; dogs"), "<root_rules/>")
    )

    assert parsed.edits == ("user.md",)
    assert [(c.file, c.parent, c.summary) for c in parsed.creates] == [
        ("pets.md", "user.md", "cats & dogs")
    ]
    assert parsed.root_rules


def test_parse_ops_reads_each_op() -> None:
    parsed = parse_ops(
        ops(
            '<op type="replace" file="a.md"><old>x</old>\n<new>y</new></op>',
            '<op type="replace" file="a.md"><old>\ncat \n</old><new> dog</new></op>',
            '<op type="append" file="a.md" section="## H">z</op>',
            "<root_rules>r</root_rules>",
        )
    )

    assert [(o.kind, o.file, o.old, o.text, o.section) for o in parsed] == [
        ("replace", "a.md", "x", "y", ""),
        ("replace", "a.md", "cat ", " dog", ""),
        ("append", "a.md", "", "z", "## H"),
        ("root_rules", ROOT, "", "r", ""),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "no block",
        ops("stray text"),
        ops('<op type="replace" file="a.md">x</op>'),
        ops('<op type="create" file="a.md">x</op>'),
        ops('<op type="append" file=a.md>x</op>'),
        "Here are the ops:\n" + ops(),
        ops() + '<op type="delete" file="user.md">x</op>',
    ],
)
def test_parse_ops_is_strict(answer: str) -> None:
    with pytest.raises(DreamError):
        parse_ops(answer)
