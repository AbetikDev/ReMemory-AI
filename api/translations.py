"""English texts of stored messages, shared with the studio interface."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

_ROW = re.compile(r'^  ("(?:[^"\\]|\\.)*"): ("(?:[^"\\]|\\.)*"),$', re.MULTILINE)


def load_server_messages(web_dir: Path) -> Callable[[str], str]:
    """Translator built from EN_SERVER in web/js/i18n_en.js, the single source of these texts.

    Texts typed by the operator have no entry there and are returned unchanged.
    """
    source = (web_dir / "js" / "i18n_en.js").read_text(encoding="utf-8")
    _, _, server_part = source.partition("export const EN_SERVER")
    rows = [(json.loads(key), json.loads(value)) for key, value in _ROW.findall(server_part)]
    exact = dict(rows)
    patterns = [
        (re.compile(re.sub(r"\\\{\d+\\\}", "(.+?)", re.escape(key)), re.DOTALL), value)
        for key, value in rows
        if "{0}" in key
    ]

    def translate(message: str) -> str:
        if message in exact:
            return exact[message]
        for pattern, value in patterns:
            found = pattern.fullmatch(message)
            if found:
                return re.sub(r"\{(\d+)\}", lambda m: found.group(int(m[1]) + 1), value)
        return message

    return translate
