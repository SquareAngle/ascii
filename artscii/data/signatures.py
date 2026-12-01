"""Remove artist signatures (e.g. `jgs`, `ejm97`, `-Row`) from a piece, keeping the drawing.

Three rules, all requiring the signature to stand alone (whitespace or the row edge on
both sides), so letters that are part of the drawing are left alone:
  * a known signature from signatures.txt, optionally after "-", "~", "by" or "art by" and
    followed by a year;
  * a dash-signed name ending a row: "-Martin", "-- Sarah Jones";
  * asciiworld footers: "[][ colin", "[][ see yuz ][]".
The removed cells become spaces; a row left blank by the removal is dropped (it held only
the signature) and the piece is re-trimmed.
"""
import re
from pathlib import Path

NAMES = [l.strip() for l in (Path(__file__).with_name("signatures.txt")).read_text().splitlines()
         if l.strip() and not l.startswith("#")]
_ALT = "|".join(re.escape(n) for n in sorted(NAMES, key=len, reverse=True))
KNOWN = re.compile(rf"(?<!\S)(?:(?:[-~]{{1,2}}|(?i:art by:?|by:?)) ?)?(?:{_ALT})'?\d{{0,4}}[.']?(?!\S)")
NOT_NAMES = {"The", "Front", "Side", "Back", "Top", "Bottom", "Left", "Right", "Not", "End"}
DASH_NAME = re.compile(r"(?<!\S)-{1,2} ?([A-Z][a-z]{2,11})(?: [A-Z]\.?)?(?: [A-Z][a-z]{1,11})?-?\s*$")
FOOTER = re.compile(r"\[\]\[ (?:see )?\w+(?: \]\[\])?\s*$")


def _blank(row: str, m: re.Match) -> str:
    return row[:m.start()] + " " * (m.end() - m.start()) + row[m.end():]


def strip_row(row: str) -> tuple[str, list[str]]:
    """Blank out every signature in one row; return the row and what was removed."""
    found = []
    for m in reversed(list(KNOWN.finditer(row))):
        found.append(m.group().strip())
        row = _blank(row, m)
    m = DASH_NAME.search(row)
    if m and m.group(1) not in NOT_NAMES:
        found.append(m.group().strip())
        row = _blank(row, m)
    m = FOOTER.search(row)
    if m:
        found.append(m.group().strip())
        row = _blank(row, m)
    return row, found


def strip_signatures(lines: list[str], trim) -> tuple[list[str], list[str]]:
    """Return the re-trimmed piece without signatures, and the signatures removed."""
    out, found = [], []
    for row in lines:
        new, f = strip_row(row)
        if not (f and not new.strip()):  # drop rows that held only a signature
            out.append(new)
        found += f
    return (trim("\n".join(out)), found) if found else (lines, [])
