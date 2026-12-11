"""Values PostgreSQL can store, made from any Python string or JSON value.

PostgreSQL refuses NUL in text and JSON, and cannot encode a lone UTF-16 surrogate
(a Python ``str`` can hold one, e.g. from a ``"\\ud800"`` escape): both become U+FFFD.
JSON cannot hold a non-finite float, which becomes its name (``"NaN"``, ``"Infinity"``,
``"-Infinity"``). The same on SQLite, so a value reads back alike on both.

Every data module that stores text it did not make itself (an id a platform chose, a
registry's description) passes it through here, on the way in and in the lookups
that must find it again.
"""

import json
import math
import re
from typing import Any

# NUL, and any surrogate code point: in a Python str that is always a lone one.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def text(value: str) -> str:
    """``value`` with NUL and lone surrogates as U+FFFD."""
    return _UNSTORABLE.sub("�", value)


def json_value(value: Any) -> Any:
    """``value`` (JSON-shaped: dicts, lists, strings, numbers, booleans, ``None``) with
    every string, keys included, made storable by ``text``, and non-finite floats as
    their names."""
    if isinstance(value, str):
        return text(value)
    if isinstance(value, dict):
        return {json_value(key): json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value
