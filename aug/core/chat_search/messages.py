"""What a chat says, derived from its events: ``turn_started`` and ``injected`` are
the user's (a follow-up turn's ``turn_started`` repeats its ``injected`` and is
skipped), ``turn_ended`` the agent's if it said anything.  A turn whose
``turn_started`` is not ``attended`` is ``automatic``, all of it."""

import bisect
from dataclasses import dataclass
from datetime import datetime

from aug.core.chat_search.types import Role
from aug.storage.events import Event

# The kinds a chat's messages come from, and its turns' automatic flags.
MESSAGE_KINDS = ("turn_started", "injected", "turn_ended")


@dataclass(frozen=True)
class Line:
    event_id: int
    conversation_id: str
    role: Role
    sent_at: datetime
    text: str


def line_of(event: Event) -> Line | None:
    """The message ``event`` is, if any (see the module docstring)."""
    data = event.data
    match event.kind:
        case "turn_started" if data.get("follow_up"):
            return None
        case "turn_started" | "injected":
            role: Role = "user"
            text = _with_files(str(data.get("text") or ""), data.get("files"))
        case "turn_ended":
            role = "agent"
            text = str(data.get("text") or "")
            if not text.strip():
                return None
        case _:
            return None
    return Line(
        event_id=event.id,
        conversation_id=event.conversation_id,
        role=role,
        sent_at=event.at,
        text=text,
    )


def attended(event: Event) -> bool:
    """Whether someone was there for this ``turn_started``'s turn (absent: yes)."""
    return event.data.get("attended", True) is not False


class TurnTracker:
    """Which turn each event belongs to: its session's last ``turn_started`` at or
    below its id.  Fed in any order: a ``turn_started`` that arrives late never stands
    for the turns after it."""

    def __init__(self) -> None:
        # session → its turn_started events seen: (id, automatic), by id
        self._starts: dict[tuple[str, str], list[tuple[int, bool]]] = {}

    def seed(self, event: Event | None, conversation_id: str, context_id: str) -> None:
        """Start knowing session ``context_id``, from the turn ``event`` (its last
        ``turn_started`` before what is fed next; None: attended) began."""
        self._starts.setdefault((conversation_id, context_id), [])
        if event is not None:
            self.automatic(event)

    def knows(self, conversation_id: str, context_id: str) -> bool:
        return (conversation_id, context_id) in self._starts

    def automatic(self, event: Event) -> bool:
        """Whether ``event`` belongs to an automatic turn; a ``turn_started`` starts one."""
        starts = self._starts.setdefault((event.conversation_id, event.context_id), [])
        if event.kind == "turn_started":
            entry = (event.id, not attended(event))
            at = bisect.bisect_left(starts, entry)
            if at == len(starts) or starts[at] != entry:
                starts.insert(at, entry)
        before = bisect.bisect_right(starts, (event.id, True))
        return starts[before - 1][1] if before else False


def _with_files(text: str, files: object) -> str:
    """The text, then the files' names: never their content."""
    names = (
        [str(f.get("filename") or "") for f in files if isinstance(f, dict) and f.get("filename")]
        if isinstance(files, list)
        else []
    )
    if not names:
        return text
    listed = "[files: " + ", ".join(names) + "]"
    return f"{text}\n{listed}" if text else listed
