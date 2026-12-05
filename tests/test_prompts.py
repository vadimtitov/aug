"""build_session_prompt: what goes into a session's system prompt, and in what order."""

import pytest

from aug.api.interfaces.telegram.interface import TelegramInterface, _parse_context_id
from aug.core.prompts import INTERFACE_PROMPTS, build_session_prompt


def _build(**overrides) -> str:
    args = {
        "workspace": "/ws",
        "agents_md": "AGENTS BODY",
        "interface": "telegram",
        "memory_index": "- user.md: who the user is",
        "skills": [("homelab", "Run the home server")],
    }
    return build_session_prompt(**{**args, **overrides})


def test_sections_come_in_a_fixed_order() -> None:
    prompt = _build()

    tags = ["<environment>", "<agents_md>", "<interface>", "<memory_index>", "<skills>"]
    positions = [prompt.index(tag) for tag in tags]
    assert positions == sorted(positions)


def test_environment_names_the_workspace_paths() -> None:
    prompt = _build(workspace="/app/data/workspace")

    assert "/app/data/workspace/memory" in prompt
    assert "/app/data/workspace/AGENTS.md" in prompt
    assert "/app/data/workspace/files/inbox" in prompt


def test_each_part_lands_in_the_prompt() -> None:
    prompt = _build()

    assert "AGENTS BODY" in prompt
    assert "- user.md: who the user is" in prompt
    assert "- homelab: Run the home server" in prompt
    assert INTERFACE_PROMPTS["telegram"].response_format.splitlines()[0] in prompt


def test_empty_parts_are_left_out() -> None:
    prompt = _build(agents_md="", memory_index="", skills=[], interface="unknown")

    for tag in ("<agents_md>", "<memory_index>", "<skills>", "<interface>"):
        assert tag not in prompt
    assert "<environment>" in prompt


def test_image_note_only_for_agents_that_describe_images() -> None:
    assert "describe_image" not in _build()
    assert "describe_image" in _build(describes_images=True)


def test_telegram_states_the_length_limit_not_a_style() -> None:
    context = INTERFACE_PROMPTS["telegram"].interface_context

    assert "4096" in context
    assert "concise" not in context.lower()


def test_same_inputs_give_the_same_bytes() -> None:
    assert _build() == _build()


def test_telegram_asks_for_file_names_in_code_tags() -> None:
    telegram = " ".join(INTERFACE_PROMPTS["telegram"].response_format.split())
    assert (
        "Wrap file names, paths and anything that looks like a domain (e.g. AGENTS.md) in "
        "<code>: in plain text and in other tags, Telegram turns them into links that "
        "don't work."
    ) in telegram

    for name, prompts in INTERFACE_PROMPTS.items():
        if name != "telegram":
            assert "file names" not in prompts.interface_context + prompts.response_format


def _id_line(prompt: str) -> str:
    return next(line for line in prompt.splitlines() if "/hooks/push" in line)


@pytest.mark.parametrize("context_id", ["tg-111-2", "tg--100222-topic-3"])
async def test_session_prompt_names_the_context_id_hooks_push_accepts(context_id: str) -> None:
    prompt = _build(context_id=context_id)

    named = _id_line(prompt).rsplit(": ", 1)[1]
    assert named == context_id
    assert '"telegram"' in _id_line(prompt)
    assert _id_line(prompt) in prompt.split("</environment>")[0]
    # /hooks/push hands a concrete id to the interface unchanged, which must parse it.
    assert await TelegramInterface().resolve_context(named) == named
    assert _parse_context_id(named)


def test_no_context_id_means_no_id_line() -> None:
    assert "/hooks/push" not in _build()
    assert "/hooks/push" not in _build(context_id="")
