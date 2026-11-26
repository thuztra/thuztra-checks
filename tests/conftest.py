# SPDX-License-Identifier: Apache-2.0
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "thuztra"

# Words that would turn the per-check report into an overall grade.
# Kept in tests only, so src/ never contains them. Matched case-insensitively.
BANNED = ["robust", "not robust", "promising", "confirmed", "verdict", "grade:"]
BANNED_RE = re.compile("|".join(re.escape(w) for w in BANNED), re.IGNORECASE)


def banned_hits(text: str) -> list[str]:
    return BANNED_RE.findall(text)
