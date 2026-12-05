"""Note tool — lightweight mid-conversation memory capture."""

from langchain_core.tools import tool

from aug.core.memory import append_note


@tool
def note(content: str) -> str:
    """Save a note for long-term memory: something worth remembering in a future
    conversation.

    Each night the notes are filed into memory's topic files, which are read when
    needed and are not part of the prompt. A rule the user wants applied always
    should be noted as such: it is filed with the hard rules, which are in every
    prompt. Procedures and how-tos belong in skills, not notes.

    Keep each note brief and self-contained.

    NEVER record passwords, tokens, API keys, authentication credentials,
    RTSP URLs with embedded passwords, or anything resembling a secret —
    even if the user mentions it directly.

    Args:
        content: Brief note to save.
    """
    append_note(content)
    return "Noted."
