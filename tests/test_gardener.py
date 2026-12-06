"""The dream's gardening step, the review state, and the hygiene code applies (H1–H3)."""

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import aug.core.memory as memory_module
from aug.core.harness.types import ModelTier
from aug.core.memory import (
    CONTEXT_EXPIRED,
    LINKS_OPEN,
    REVIEW_STATE,
    ROOT,
    DreamError,
    Link,
    MemoryTree,
    build_root,
    parse_root,
    pick_for_garden,
    run_light_consolidation,
    split_links,
)

NOW = datetime(2026, 11, 22, 3, 0, tzinfo=UTC)
NOTE = "[2026-11-21 09:00:00 UTC] has a cat called Pixel\n"
# The gardening prompt names the files under review; the notes step's prompts don't.
_GARDEN_MARK = "The files to review tonight:"


@pytest.fixture
def clock(monkeypatch) -> list[datetime]:
    """The time the dream sees: a one-item list the test may change."""
    now = [NOW]
    monkeypatch.setattr(memory_module, "_now", lambda: now[0])
    return now


@pytest.fixture
def memory(workspace: Path, clock) -> Path:
    """root → user.md (→ home.md, garden.md), context.md, self.md; no notes.  By size:
    user.md, context.md, home.md, self.md, garden.md."""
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
        "# User\n\n- Works as a teacher.\n- Likes tea.\n- Likes tea a lot.\n\n"
        f"{LINKS_OPEN}\n→ home.md: the flat\n→ garden.md:   tomatoes,  the shed\n"
        "<!-- /links -->\n"
    )
    (folder / "home.md").write_text("Lives in a flat with a balcony.\n")
    (folder / "garden.md").write_text("Grows tomatoes.\n")
    (folder / "context.md").write_text("## Upcoming\n- [2026-12-01] Dentist appointment.\n")
    (folder / "self.md").write_text("I am a helpful assistant.\n")
    (folder / "notes.md").write_text("")
    return folder


class _Harness:
    """Answers the notes step's calls from *notes* and the gardening calls from
    *garden*, in turn; records every call."""

    def __init__(self, *, notes=(), garden=(), during=None) -> None:
        self.notes, self.garden = list(notes), list(garden)
        self.calls: list[tuple[str, ModelTier]] = []
        self.during = during

    @property
    def garden_prompts(self) -> list[str]:
        return [prompt for prompt, _ in self.calls if _GARDEN_MARK in prompt]

    async def oneshot(self, prompt: str, tier: ModelTier = ModelTier.STRONG, *, system=""):
        assert system
        self.calls.append((prompt, tier))
        if self.during:
            self.during(len(self.calls) - 1)
        replies = self.garden if _GARDEN_MARK in prompt else self.notes
        return replies.pop(0) if replies else ""


def ops(*items: str) -> str:
    return "<ops>\n" + "\n".join(items) + "\n</ops>"


def summary(name: str, text: str = "s") -> str:
    return f'<op type="summary" file="{name}">{text}</op>'


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def body(folder: Path, name: str) -> str:
    return split_links((folder / name).read_text())[0]


def review_state(folder: Path) -> dict[str, str]:
    return json.loads((folder / REVIEW_STATE).read_text())


# ---------------------------------------------------------------------------
# The gardening step (G1 to G7)
# ---------------------------------------------------------------------------


async def test_a_night_without_notes_still_gardens(memory: Path) -> None:
    # S1
    harness = _Harness(
        garden=[
            ops(
                '<op type="replace" file="user.md"><old>- Likes tea.\n- Likes tea a lot.</old>'
                "<new>- Likes tea a lot.</new></op>",
                summary("user.md", "who the user is"),
            )
        ]
    )

    assert await run_light_consolidation(harness) is False

    assert [tier for _, tier in harness.calls] == [ModelTier.MEDIUM]
    prompt = harness.garden_prompts[0]
    assert "Today: 2026-11-22" in prompt
    assert '<file name="user.md" parent="MEMORY.md">' in prompt
    assert '<file name="context.md" parent="MEMORY.md">' in prompt
    assert "Lives in a flat" not in prompt  # not picked
    assert "- home.md (parent user.md, " in prompt  # the map
    assert "Reply in the language the user writes in." in prompt
    assert LINKS_OPEN not in prompt
    assert body(memory, "user.md") == "# User\n\n- Works as a teacher.\n- Likes tea a lot."
    assert review_state(memory) == {"user.md": NOW.isoformat(), "context.md": NOW.isoformat()}


def test_the_oldest_review_goes_first_then_the_larger_file(memory: Path) -> None:
    tree = MemoryTree(memory)

    assert pick_for_garden(tree, {}) == ["user.md", "context.md"]
    assert pick_for_garden(
        tree,
        {
            "user.md": "2026-11-20T03:00:00+00:00",
            "context.md": "2026-11-21T03:00:00+00:00",
            "home.md": "2026-11-21T03:00:00+00:00",
            "self.md": "2026-11-19T03:00:00+00:00",
            "garden.md": "2026-11-21T03:00:00+00:00",
        },
    ) == ["self.md", "user.md"]
    assert pick_for_garden(tree, {"user.md": "2026-11-20T03:00:00+00:00"}) == [
        "context.md",
        "home.md",
    ]


async def test_every_file_is_reviewed_within_half_as_many_nights(memory: Path, clock) -> None:
    # S2: over many nights, every window of ⌈files/2⌉ nights reviews every file.
    files = MemoryTree(memory).files()
    window = math.ceil(len(files) / 2)
    reviewed_on: list[set[str]] = []
    for night in range(12):
        clock[0] = NOW + timedelta(days=night)
        before = review_state(memory) if (memory / REVIEW_STATE).exists() else {}
        await run_light_consolidation(_Harness(garden=[ops()]))
        after = review_state(memory)
        reviewed_on.append({name for name in after if after[name] != before.get(name)})

    assert all(len(night) == 2 for night in reviewed_on)
    for start in range(len(reviewed_on) - window + 1):
        assert set().union(*reviewed_on[start : start + window]) == set(files)


async def test_a_gardening_failure_keeps_the_notes_step_result(memory: Path) -> None:
    # S3: the notes step writes; gardening fails twice; nothing changes after the notes
    # step, and the run still succeeds.
    (memory / "notes.md").write_text(NOTE)
    after_notes: dict[str, bytes] = {}

    def during(call: int) -> None:
        if call == 2:  # the first gardening call: the notes step is written
            after_notes.update(snapshot(memory))

    bad = ops(
        '<op type="append" file="user.md">- Has a cat.</op>',
        summary("user.md"),
        '<op type="replace" file="context.md"><old>missing</old><new>x</new></op>',
    )
    harness = _Harness(
        notes=[
            '<plan><edit file="home.md"/></plan>',
            ops(
                '<op type="append" file="home.md">Has a cat called Pixel.</op>', summary("home.md")
            ),
        ],
        garden=[bad, bad],
        during=during,
    )

    assert await run_light_consolidation(harness) is True

    assert len(harness.calls) == 4  # plan, edit, two gardening attempts
    assert body(memory, "home.md").endswith("Has a cat called Pixel.")
    assert (memory / "notes.md").read_text() == ""
    assert snapshot(memory) == after_notes
    assert not (memory / REVIEW_STATE).exists()


async def test_a_failed_notes_step_still_gardens(memory: Path) -> None:
    (memory / "notes.md").write_text(NOTE)
    harness = _Harness(notes=["no plan", "no plan"], garden=[ops()])

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert (memory / "notes.md").read_text() == NOTE
    assert set(review_state(memory)) == {"user.md", "context.md"}


async def test_a_night_makes_at_most_three_medium_calls(memory: Path) -> None:
    # S7
    (memory / "notes.md").write_text(NOTE)
    harness = _Harness(
        notes=[
            '<plan><edit file="home.md"/></plan>',
            ops('<op type="append" file="home.md">A cat.</op>', summary("home.md")),
        ],
        garden=[ops()],
    )

    await run_light_consolidation(harness)

    assert [tier for _, tier in harness.calls] == [ModelTier.MEDIUM] * 3


async def test_the_gardener_appends_to_a_file_it_did_not_pick(memory: Path) -> None:
    harness = _Harness(
        garden=[
            ops(
                '<op type="replace" file="user.md"><old>\n- Likes tea a lot.</old><new></new></op>',
                summary("user.md", "who the user is"),
                '<op type="append" file="self.md">- Likes tea a lot.</op>',
                summary("self.md", "the assistant, and tea"),
            )
        ]
    )

    await run_light_consolidation(harness)

    assert body(memory, "self.md") == "I am a helpful assistant.\n- Likes tea a lot."
    assert "Likes tea a lot" not in body(memory, "user.md")
    assert parse_root((memory / ROOT).read_text())[1][2].line == (
        "- self.md: the assistant, and tea"
    )
    assert "self.md" not in review_state(memory)


@pytest.mark.parametrize(
    "answer",
    [
        ops(
            '<op type="replace" file="home.md"><old>flat</old><new>house</new></op>',
            summary("home.md"),
        ),
        ops('<op type="rewrite" file="home.md">A house.</op>', summary("home.md")),
        ops(summary("home.md", "a summary written without reading the file")),
        ops('<op type="append" file="notes.md">x</op>'),
        ops('<op type="append" file="archive/old.md">x</op>'),
    ],
    ids=["replace", "rewrite", "summary only", "notes.md", "archive"],
)
async def test_the_gardener_may_only_append_to_a_file_it_did_not_pick(
    memory: Path, answer: str
) -> None:
    before = snapshot(memory)

    await run_light_consolidation(_Harness(garden=[answer, answer]))

    assert snapshot(memory) == before  # the review state is not written either


async def test_the_gardener_may_edit_a_file_it_creates(memory: Path) -> None:
    harness = _Harness(
        garden=[
            ops(
                '<op type="create" file="drinks.md" parent="user.md" summary="drinks">'
                "- Likes tea.</op>",
                '<op type="append" file="drinks.md">- Likes tea a lot.</op>',
                '<op type="replace" file="user.md"><old>- Likes tea.\n- Likes tea a lot.\n'
                "</old><new></new></op>",
                summary("user.md", "who the user is"),
            )
        ]
    )

    await run_light_consolidation(harness)

    assert body(memory, "drinks.md") == "- Likes tea.\n- Likes tea a lot."
    assert split_links((memory / "user.md").read_text())[1][-1].line == "- drinks.md: drinks"
    assert set(review_state(memory)) == {"user.md", "context.md", "drinks.md"}


async def test_the_gardener_moves_a_rule_to_the_hard_rules(memory: Path) -> None:
    harness = _Harness(
        garden=[
            ops(
                '<op type="replace" file="user.md"><old>\n- Likes tea a lot.</old><new></new></op>',
                summary("user.md", "who the user is"),
                "<root_rules>Reply in the language the user writes in.\n"
                "Use metric units.</root_rules>",
            )
        ]
    )

    await run_light_consolidation(harness)

    rules, hubs = parse_root((memory / ROOT).read_text())
    assert rules == "Reply in the language the user writes in.\nUse metric units."
    assert [link.child for link in hubs] == ["user.md", "context.md", "self.md"]


async def test_a_valid_answer_without_ops_records_the_review(memory: Path) -> None:
    before = snapshot(memory)

    await run_light_consolidation(_Harness(garden=[ops()]))

    after = snapshot(memory)
    assert set(after) - set(before) == {REVIEW_STATE}
    assert all(after[name] == data for name, data in before.items())
    assert set(review_state(memory)) == {"user.md", "context.md"}


async def test_an_invalid_answer_does_not_record_the_review(memory: Path) -> None:
    before = snapshot(memory)
    harness = _Harness(garden=["Everything looks fine.", "Everything looks fine."])

    assert await run_light_consolidation(harness) is False

    assert len(harness.calls) == 2  # retried once, never raised
    assert snapshot(memory) == before


async def test_the_review_state_is_never_memory(memory: Path) -> None:
    await run_light_consolidation(_Harness(garden=[ops()]))
    harness = _Harness(garden=[ops()])

    await run_light_consolidation(harness)

    assert REVIEW_STATE not in harness.garden_prompts[0]
    assert REVIEW_STATE not in (memory / ROOT).read_text()
    assert REVIEW_STATE not in MemoryTree(memory).files()


async def test_an_unreadable_review_state_counts_as_never_reviewed(memory: Path) -> None:
    (memory / REVIEW_STATE).write_text("not json")

    await run_light_consolidation(_Harness(garden=[ops()]))

    assert set(review_state(memory)) == {"user.md", "context.md"}


# ---------------------------------------------------------------------------
# H2: a changed body needs a summary op
# ---------------------------------------------------------------------------


async def test_a_changed_body_without_a_summary_fails_the_notes_step(memory: Path) -> None:
    # S5
    (memory / "notes.md").write_text(NOTE)
    reply = [
        '<plan><edit file="home.md"/></plan>',
        ops('<op type="append" file="home.md">A cat.</op>'),
    ]
    before = snapshot(memory)
    harness = _Harness(notes=[*reply, *reply], garden=["", ""])

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert snapshot(memory) == before


async def test_a_changed_body_without_a_summary_fails_gardening(memory: Path) -> None:
    answer = ops('<op type="replace" file="user.md"><old>teacher.</old><new>nurse.</new></op>')
    before = snapshot(memory)

    await run_light_consolidation(_Harness(garden=[answer, answer]))

    assert snapshot(memory) == before


@pytest.mark.parametrize(
    "answer",
    [
        ops(
            '<op type="replace" file="user.md"><old>teacher.</old><new>nurse.</new></op>',
            summary("user.md", "who the user is</old>"),
        ),
        ops(
            '<op type="replace" file="user.md"><old>teacher.</old><new>nurse.</new></op>',
            summary("user.md", "who the user is\nand what they like"),
        ),
        ops(
            '<op type="append" file="user.md">- Has a cat.<op type="summary" file="user.md">x</op>',
            summary("user.md"),
        ),
        ops('<op type="append" file="user.md">- Has a cat. <op</op>', summary("user.md")),
    ],
    ids=[
        "a stray </old> in a summary",
        "a multi-line summary",
        "a <op inside append text",
        "an unclosed <op at the end of append text",
    ],
)
async def test_leftover_format_markup_fails_gardening(memory: Path, answer: str) -> None:
    before = snapshot(memory)
    harness = _Harness(garden=[answer, answer])

    assert await run_light_consolidation(harness) is False

    assert len(harness.calls) == 2  # retried once
    assert snapshot(memory) == before


async def test_a_hub_summary_updates_its_line_in_the_root(memory: Path) -> None:
    harness = _Harness(
        garden=[
            ops(
                '<op type="append" file="context.md" section="## Upcoming">'
                "- [2026-12-03] Haircut.</op>",
                summary("context.md", "appointments coming up"),
            )
        ]
    )

    await run_light_consolidation(harness)

    hubs = parse_root((memory / ROOT).read_text())[1]
    assert hubs[1].line == "- context.md: appointments coming up"


# ---------------------------------------------------------------------------
# H1: expired context entries go to the archive
# ---------------------------------------------------------------------------

_CONTEXT = (
    "## Upcoming\n"
    "- [2026-12-01] Dentist appointment.\n"
    "\n"
    "## Recent\n"
    "- [2026-10-11] Exactly six weeks ago.\n"
    "- [2026-10-10] Six weeks and a day ago.\n"
    "- [2026-01-05] Long ago.\n"
    "- An undated item.\n"
    "[2026-01-05] Not a list item.\n"
)


async def test_an_old_context_entry_moves_to_the_archive(memory: Path) -> None:
    # S4
    (memory / "context.md").write_text(_CONTEXT)

    await run_light_consolidation(_Harness(garden=[ops()]))

    assert body(memory, "context.md") == (
        "## Upcoming\n- [2026-12-01] Dentist appointment.\n\n## Recent\n"
        "- [2026-10-11] Exactly six weeks ago.\n- An undated item.\n"
        "[2026-01-05] Not a list item."
    )
    assert (memory / CONTEXT_EXPIRED).read_text() == (
        "- [2026-10-10] Six weeks and a day ago.\n- [2026-01-05] Long ago.\n"
    )


async def test_expired_entries_are_appended_to_the_archive(memory: Path) -> None:
    (memory / CONTEXT_EXPIRED).write_text("- [2025-01-01] Expired before.")
    (memory / "context.md").write_text("- [2026-01-05] Long ago.\n- [2026-11-20] Recent.\n")

    await run_light_consolidation(_Harness(garden=[ops()]))

    assert (memory / CONTEXT_EXPIRED).read_text() == (
        "- [2025-01-01] Expired before.\n- [2026-01-05] Long ago.\n"
    )
    assert body(memory, "context.md") == "- [2026-11-20] Recent."


async def test_an_expiry_and_the_notes_step_are_written_together(memory: Path, monkeypatch) -> None:
    # A failure while writing the notes step undoes its edits and the expiry alike.
    (memory / "context.md").write_text(_CONTEXT)
    (memory / "notes.md").write_text(NOTE)
    real_replace = memory_module.os.replace
    failures = []

    def flaky_replace(src, dst):
        if Path(dst).name == "notes.md":
            # Everything else is in place: the expiry and the notes step's edit.
            context = body(memory, "context.md")
            assert "Long ago" not in context and "Six weeks and a day ago" not in context
            assert (memory / CONTEXT_EXPIRED).read_text() == (
                "- [2026-10-10] Six weeks and a day ago.\n- [2026-01-05] Long ago.\n"
            )
            assert "A cat." in body(memory, "home.md")
            failures.append(dst)
            raise OSError(28, "No space left on device")
        real_replace(src, dst)

    monkeypatch.setattr(memory_module.os, "replace", flaky_replace)
    reply = [
        '<plan><edit file="home.md"/></plan>',
        ops('<op type="append" file="home.md">A cat.</op>', summary("home.md")),
    ]
    before = snapshot(memory)
    harness = _Harness(notes=[*reply, *reply], garden=["", ""])

    with pytest.raises(DreamError):
        await run_light_consolidation(harness)

    assert len(failures) == 2  # both attempts of the notes step reached the failure
    assert snapshot(memory) == before
    assert not (memory / CONTEXT_EXPIRED).exists()


async def test_the_notes_step_expires_entries_too(memory: Path) -> None:
    (memory / "context.md").write_text(_CONTEXT)
    (memory / "notes.md").write_text(NOTE)
    harness = _Harness(
        notes=[
            '<plan><edit file="home.md"/></plan>',
            ops('<op type="append" file="home.md">A cat.</op>', summary("home.md")),
        ],
        garden=["", ""],  # gardening fails: the notes step did the expiry
    )

    await run_light_consolidation(harness)

    assert "Long ago" not in body(memory, "context.md")
    assert "Long ago" in (memory / CONTEXT_EXPIRED).read_text()


async def test_an_archive_folder_symlinked_out_of_memory_is_never_written(
    memory: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "context-expired.md").write_text("untouched\n")
    (memory / "archive").rmdir()
    (memory / "archive").symlink_to(outside, target_is_directory=True)
    (memory / "context.md").write_text(_CONTEXT)
    before = snapshot(memory)

    await run_light_consolidation(_Harness(garden=[ops(), ops()]))

    assert sorted(p.name for p in outside.iterdir()) == ["context-expired.md"]
    assert (outside / "context-expired.md").read_text() == "untouched\n"
    assert snapshot(memory) == before


async def test_a_refreshed_entry_stays(memory: Path) -> None:
    (memory / "context.md").write_text("- [2026-01-05] Still looking for a flat.\n")
    harness = _Harness(
        garden=[
            ops(
                '<op type="replace" file="context.md"><old>2026-01-05</old>'
                "<new>2026-11-22</new></op>",
                summary("context.md", "what is going on now"),
            )
        ]
    )

    await run_light_consolidation(harness)

    assert body(memory, "context.md") == "- [2026-11-22] Still looking for a flat."
    assert not (memory / CONTEXT_EXPIRED).exists()
