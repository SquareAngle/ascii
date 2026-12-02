"""Remove captions (titles, comments, credits written as text) from the top and bottom of a
piece, so the model never learns to draw text under its pictures.

A caption row is text: at least half its ink is letters, it has a 3+ letter word and at
most 3 drawing characters (so a row holding part of the drawing plus a name is kept), or
it is a chris.com title line like `-=[ church ]=-  5/97`. Runs of caption rows are removed
from the top and bottom edges when a blank row separates them from the drawing, or when
they read as prose (2+ words, 70%+ letters) even without one. Text inside the drawing
(labels, speech bubbles) is left alone.
"""
import re

WORD = re.compile(r"[A-Za-z]{3,}")
TITLE = re.compile(r"^\s*-=\[.*\]=-")
PLAIN = set(" .,!?'\":;-()")  # characters prose uses; anything else non-alphanumeric is drawing


def _letters(row: str) -> float:
    ink = [c for c in row if c != " "]
    return sum(c.isalpha() for c in ink) / max(1, len(ink))


def _drawing_chars(row: str) -> int:
    return sum(not c.isalnum() and c not in PLAIN for c in row)


def is_text(row: str) -> bool:
    return bool(TITLE.match(row)) or (_letters(row) >= 0.5 and bool(WORD.search(row))
                                      and _drawing_chars(row) <= 3)


def is_prose(row: str) -> bool:
    return bool(TITLE.match(row)) or (is_text(row) and _letters(row) >= 0.7 and len(WORD.findall(row)) >= 2)


def _edge_run(rows):
    """Number of leading rows to drop: a run of text rows (blank rows allowed inside it)
    ending at a blank row, or a run of prose rows."""
    i, last_text = 0, 0
    while i < len(rows) and (not rows[i].strip() or is_text(rows[i])):
        if rows[i].strip():
            last_text = i + 1
        i += 1
    if last_text and last_text < len(rows) and not rows[last_text].strip():
        return last_text  # separated from the drawing by a blank row
    j = 0
    while j < len(rows) and rows[j].strip() and is_prose(rows[j]):
        j += 1
    return j


def strip_captions(lines: list[str], trim) -> tuple[list[str], list[str]]:
    """Return the piece without top/bottom captions, and the caption rows removed."""
    top = _edge_run(lines)
    rest = lines[top:]
    bottom = _edge_run(rest[::-1])
    removed = [r.strip() for r in lines[:top] + (rest[len(rest) - bottom:] if bottom else []) if r.strip()]
    if not removed:
        return lines, []
    body = rest[:len(rest) - bottom] if bottom else rest
    return trim("\n".join(body)), removed
