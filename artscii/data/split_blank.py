"""Split collages along fully blank rows and columns into their separate drawings.

Guillotine cuts, applied recursively: cut a piece at every band of at least ROW_GAP fully
blank rows; if that gives fewer than two drawings, try bands of at least COL_GAP fully blank
columns instead. A part too small to be a drawing on its own (a caption, a signature, a few
stars) is merged back into its nearest neighbour, so captions stay with their drawing and a
cut only happens when it separates at least two real drawings.
"""
ROW_GAP = 2  # 1 cuts single drawings with an internal blank row (lions, skeletons, maps)
COL_GAP = 2
MIN_H, MIN_W, MIN_INK = 3, 6, 15  # the too_small filter in clean.py


def _ink(lines):
    return sum(c != " " for l in lines for c in l)


def _big(lines):
    return (len(lines) >= MIN_H and max((len(l) for l in lines), default=0) >= MIN_W
            and _ink(lines) >= MIN_INK)


def _bands(blank, min_gap):
    """(start, end) of each run of non-blank lines, split where >= min_gap blanks in a row."""
    parts, start, gap = [], None, 0
    for i, b in enumerate(blank + [True] * min_gap):
        if not b:
            if start is None:
                start = i
            gap = 0
            end = i + 1
        else:
            gap += 1
            if start is not None and gap >= min_gap:
                parts.append((start, end))
                start = None
    return parts


def _merge_small(parts, take):
    """Merge parts that are too small into the closest neighbour (by gap)."""
    parts = list(parts)
    while len(parts) > 1:
        small = [i for i, p in enumerate(parts) if not _big(p["lines"])]
        if not small:
            break
        i = small[0]
        gaps = [(parts[i]["a"] - parts[i - 1]["b"], i - 1) if i > 0 else None,
                (parts[i + 1]["a"] - parts[i]["b"], i + 1) if i + 1 < len(parts) else None]
        _, j = min(g for g in gaps if g)
        lo, hi = sorted((i, j))
        a, b = parts[lo]["a"], parts[hi]["b"]
        parts[lo:hi + 1] = [dict(a=a, b=b, lines=take(a, b))]
    return parts


def split_blank(lines: list[str], trim) -> list[list[str]]:
    """Return the separate drawings in `lines` (just [lines] if it is one drawing)."""
    w = max(len(l) for l in lines)
    if len(lines) < 2 * MIN_H and w < 2 * MIN_W:  # too small to hold two drawings
        return [lines]
    grid = [l.ljust(w) for l in lines]
    rows = lambda a, b: trim("\n".join(grid[a:b]))
    cols = lambda a, b: trim("\n".join(r[a:b] for r in grid))
    for blank, gap, take in (([not r.strip() for r in grid], ROW_GAP, rows),
                             ([all(r[j] == " " for r in grid) for j in range(w)], COL_GAP, cols)):
        bands = _bands(blank, gap)
        if len(bands) < 2:
            continue
        parts = _merge_small([dict(a=a, b=b, lines=take(a, b)) for a, b in bands], take)
        if len(parts) >= 2:
            return [q for p in parts for q in split_blank(p["lines"], trim)]
    return [lines]
