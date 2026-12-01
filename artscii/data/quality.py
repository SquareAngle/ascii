"""Per-piece quality heuristics for ASCII art, to find out which ones pick out "good" pieces.

Every metric is a small pure function of the piece's rectangle (trimmed lines padded to
h x w). Values are floats; None means "undefined for this piece" (e.g. stroke continuity
when the piece has no stroke characters).

    python -m artscii.data.quality      # -> ~/artscii_data/quality/{pieces,metrics}.jsonl

Pieces: every kept piece (train + val) plus a sample of rejected ones (needs
`python -m artscii.data.clean --dump_rejected`), so the metrics can be compared against
what the current filters throw away.
"""
import argparse
import hashlib
import json
import math
import random
import re
import zlib
from collections import Counter
from multiprocessing import Pool

from artscii.data.clean import HEAVY, LINE, WORD
from artscii.scrape.common import DATA_ROOT

WINDOW = 10  # cells in the sliding window for text detection
TEXT_ROW = 6  # letters in one window that make a row "text-like"
CANVAS = (64, 32)  # (w, h) the model trains on

CLASSES = {  # character-mix shares, as fractions of ink
    "alpha_frac": str.isalpha,
    "upper_frac": str.isupper,
    "digit_frac": str.isdigit,
    "punct_dot_frac": lambda c: c in ".,:;",
    "quote_frac": lambda c: c in "\"'`",
    "slash_frac": lambda c: c in "/\\",
    "vert_frac": lambda c: c in "|!",
    "horiz_frac": lambda c: c in "_-=~",
    "curve_frac": lambda c: c in "()[]{}<>",
    "stroke_frac": lambda c: c in LINE,
    "heavy_frac": lambda c: c in HEAVY,
}
MIRROR_LR = {a: b for p in ["/\\", "()", "<>", "[]", "{}", "db", "pq"] for a, b in (p, p[::-1])}
MIRROR_UD = {a: b for p in ["/\\", "^v", "MW", "bp", "dq"] for a, b in (p, p[::-1])}
# Where each stroke character's line continues: (drow, dcol) offsets.
CONTINUES = {"/": [(-1, 1), (1, -1)], "\\": [(-1, -1), (1, 1)], "|": [(-1, 0), (1, 0)],
             "_": [(0, -1), (0, 1)], "-": [(0, -1), (0, 1)]}
NEIGHBORS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


def piece_key(art: str) -> str:
    """Same id as clean.dedup_key and tanmayi-dev's caption piece_key."""
    return hashlib.sha1(art.replace("\n", "").replace(" ", "").encode()).hexdigest()


def rect(art: str) -> list[str]:
    lines = art.split("\n")
    w = max(len(l) for l in lines)
    return [l.ljust(w) for l in lines]


def entropy(counts) -> float:
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c) if n else 0.0


def longest_run(flags) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def window_max(row: str, pred, k=WINDOW) -> int:
    hits = [pred(c) for c in row]
    if len(hits) <= k:
        return sum(hits)
    s = best = sum(hits[:k])
    for i in range(k, len(hits)):
        s += hits[i] - hits[i - k]
        best = max(best, s)
    return best


# --- metric groups: each takes the rectangle g (list of equal-length rows) ---

def size_metrics(g):
    h, w = len(g), len(g[0])
    ink = sum(c != " " for r in g for c in r)
    return dict(h=h, w=w, ink=ink, aspect=w / h, blank_frac=1 - ink / (h * w),
                fits_64x32=float(w <= CANVAS[0] and h <= CANVAS[1]))


def char_metrics(g):
    chars = [c for r in g for c in r if c != " "]
    n = max(1, len(chars))
    counts = Counter(chars)
    out = dict(n_unique=len(counts), char_entropy=entropy(counts.values()),
               top_char_frac=max(counts.values()) / n if counts else 0.0)
    out.update({name: sum(map(pred, chars)) / n for name, pred in CLASSES.items()})
    return out


def text_metrics(g):
    h, w = len(g), len(g[0])
    alpha_win = [window_max(r, str.isalpha) for r in g]
    words = [m for r in g for m in re.finditer(r"[A-Za-z]+", r)]
    rows = [r.rstrip() for r in g]
    nonempty = [r for r in rows if r]
    lens = [len(r) for r in nonempty]
    mean = sum(lens) / len(lens)
    signature = 0.0
    for i, r in enumerate(g):
        for m in re.finditer(r"[A-Za-z]+", r):
            edge = i in (0, h - 1) or m.start() == 0 or m.end() == len(rows[i])
            if 2 <= len(m.group()) <= 6 and edge:
                signature = 1.0
    return dict(max_alpha_window=max(alpha_win),
                text_rows=sum(a >= TEXT_ROW for a in alpha_win) / h,
                max_word_len=max((len(m.group()) for m in words), default=0),
                n_words=sum(len(WORD.findall(r)) for r in g),
                max_digit_window=max(window_max(r, str.isdigit) for r in g),
                signature_like=signature,
                left_align_frac=sum(r[0] != " " for r in nonempty) / len(nonempty),
                row_len_std=math.sqrt(sum((l - mean) ** 2 for l in lens) / len(lens)) / w)


def layout_metrics(g):
    h, w = len(g), len(g[0])
    row_d = [sum(c != " " for c in r) / w for r in g]
    col_d = [sum(g[i][j] != " " for i in range(h)) / h for j in range(w)]
    std = lambda xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / len(xs))
    border = {(i, j) for i in range(h) for j in (0, w - 1)} | \
             {(i, j) for i in (0, h - 1) for j in range(w)}
    nonempty = [r for r in g if r.strip()]
    rc = Counter(nonempty)
    text = "\n".join(g).encode()
    return dict(row_density_std=std(row_d), col_density_std=std(col_d),
                full_rows_frac=sum(d >= 0.9 for d in row_d) / h,
                edge_ink_frac=sum(g[i][j] != " " for i, j in border) / len(border),
                enclosed_blank_frac=enclosed_blank(g) / (h * w),
                unique_row_frac=len(set(g)) / h,
                dup_row_frac=sum(rc[r] > 1 for r in nonempty) / max(1, len(nonempty)),
                max_run_frac=max(longest_run_char(r) for r in g) / w,
                max_row_gap=longest_run(d == 0 for d in row_d),
                max_col_gap=longest_run(d == 0 for d in col_d),
                compress_ratio=len(zlib.compress(text, 9)) / len(text))


def longest_run_char(row: str) -> int:
    best, cur, prev = 0, 0, None
    for c in row:
        cur = cur + 1 if c == prev and c != " " else (1 if c != " " else 0)
        prev = c
        best = max(best, cur)
    return best


def enclosed_blank(g) -> int:
    """Blank cells not reachable from outside the box through blank cells (4-connected):
    the insides of outlines."""
    h, w = len(g), len(g[0])
    seen = [[False] * w for _ in range(h)]
    stack = [(i, j) for i in range(h) for j in range(w)
             if (i in (0, h - 1) or j in (0, w - 1)) and g[i][j] == " "]
    for i, j in stack:
        seen[i][j] = True
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < h and 0 <= b < w and not seen[a][b] and g[a][b] == " ":
                seen[a][b] = True
                stack.append((a, b))
    return sum(g[i][j] == " " and not seen[i][j] for i in range(h) for j in range(w))


def stroke_metrics(g):
    h, w = len(g), len(g[0])
    ink = lambda i, j: 0 <= i < h and 0 <= j < w and g[i][j] != " "
    cells = [(i, j) for i in range(h) for j in range(w) if g[i][j] != " "]
    nbrs = {(i, j): sum(ink(i + a, j + b) for a, b in NEIGHBORS) for i, j in cells}
    # connected components (8-neighbourhood)
    left, sizes = set(cells), []
    while left:
        stack, size = [left.pop()], 0
        while stack:
            i, j = stack.pop()
            size += 1
            for a, b in NEIGHBORS:
                if (i + a, j + b) in left:
                    left.remove((i + a, j + b))
                    stack.append((i + a, j + b))
        sizes.append(size)
    strokes = [(i, j) for i, j in cells if g[i][j] in CONTINUES]
    cont = [any(ink(i + a, j + b) for a, b in CONTINUES[g[i][j]]) for i, j in strokes]
    pairs = [(r[j], r[j + 1]) for r in g for j in range(w - 1) if r[j] != " " and r[j + 1] != " "]
    n = max(1, len(cells))
    return dict(n_components=len(sizes), largest_comp_frac=max(sizes, default=0) / n,
                isolated_frac=sum(v == 0 for v in nbrs.values()) / n,
                mean_neighbors=sum(nbrs.values()) / n,
                stroke_continuity=sum(cont) / len(cont) if cont else None,
                h_transition_frac=(sum(a != b for a, b in pairs) / len(pairs)) if pairs else None,
                bigram_entropy=entropy(Counter(pairs).values()))


WORDISH = re.compile(r"[A-Za-z][a-z]{2,}|[A-Z]{3,}")  # Word, word or WORD (not "VvV")
PROSE = re.compile(r"[A-Za-z]{2,}(?:[ ,.'!?;:-]{1,3}[A-Za-z]{1,}){2,}")  # 3+ words in a row
QUOTED = re.compile(r"^[>:]([ >:]|$)|^\|> ")  # email quoting at column 0: "> ", ">>", ": ", "|> "
EMAIL_URL = re.compile(r"\S+@\S+\.[a-z]{2,}|https?://|www\.|\.(com|org|net|edu)\b", re.I)
ORIENT = {"/": 0, "\\": 1, "|": 2, "_": 3, "-": 4}
RUN_DIR = {"|": (1, 0), "!": (1, 0), "_": (0, 1), "-": (0, 1), "=": (0, 1), "/": (1, -1),
           "\\": (1, 1)}


def components(cells) -> list[int]:
    """Sizes of 8-connected groups of ink cells, largest first."""
    left, sizes = set(cells), []
    while left:
        stack, size = [left.pop()], 0
        while stack:
            i, j = stack.pop()
            size += 1
            for a, b in NEIGHBORS:
                if (i + a, j + b) in left:
                    left.remove((i + a, j + b))
                    stack.append((i + a, j + b))
        sizes.append(size)
    return sorted(sizes, reverse=True)


def box_dim(g):
    """Box-counting dimension of the ink between scales 1, 2 and 4: ~1 for lines, ~2 for
    solid fills. None for pieces too small to measure."""
    h, w = len(g), len(g[0])
    if min(h, w) < 8:
        return None
    pts = []
    for s in (1, 2, 4):
        n = len({(i // s, j // s) for i in range(h) for j in range(w) if g[i][j] != " "})
        pts.append((math.log(1 / s), math.log(max(1, n))))
    mx, my = sum(x for x, _ in pts) / 3, sum(y for _, y in pts) / 3
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def straight_runs(g):
    """Lengths of straight lines drawn with one stroke character along its own direction
    (| down, _ across, / and \\ diagonally)."""
    h, w = len(g), len(g[0])
    at = lambda i, j: g[i][j] if 0 <= i < h and 0 <= j < w else " "
    runs = []
    for i in range(h):
        for j in range(w):
            c = g[i][j]
            if c in RUN_DIR:
                di, dj = RUN_DIR[c]
                if at(i - di, j - dj) == c:
                    continue  # not the start of a run
                k = 1
                while at(i + k * di, j + k * dj) == c:
                    k += 1
                runs.append((c, k))
    return runs


def content_metrics(g):
    h, w = len(g), len(g[0])
    cells = [(i, j) for i in range(h) for j in range(w) if g[i][j] != " "]
    n = max(1, len(cells))
    inked = set(cells)
    sizes = components(cells)
    # how many groups it takes to cover 90% of the ink: 1 for one drawing, more for collages
    acc, comps90 = 0, 0
    for s in sizes:
        if acc >= 0.9 * n:
            break
        acc, comps90 = acc + s, comps90 + 1
    words = [m.group() for r in g for m in WORDISH.finditer(r)]
    letters = "".join(c for wd in (m.group() for r in g for m in re.finditer(r"[A-Za-z]{3,}", r))
                      for c in wd).lower()
    prose = [sum(len(m.group().replace(" ", "")) for m in PROSE.finditer(r)) for r in g]
    quoted = sum(bool(QUOTED.match(r)) for r in g)
    interior = sum(all((i + a, j + b) in inked for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0)))
                   for i, j in cells)
    orient = Counter(ORIENT[c] for r in g for c in r if c in ORIENT)
    runs = straight_runs(g)
    long_ink = sum(k for c, k in runs if k >= 3 and k >= 0.5 * (h if RUN_DIR[c][1] == 0 else w))
    dens = [sum(c != " " for c in r) / w for r in g]
    mean = sum(dens) / h
    var = sum((d - mean) ** 2 for d in dens) or 1e-9
    period = max((sum((dens[i] - mean) * (dens[i + lag] - mean) for i in range(h - lag)) / var
                  for lag in range(2, h // 2 + 1)), default=None)
    ci = sum(i for i, _ in cells) / n
    cj = sum(j for _, j in cells) / n
    local = []
    for i, j in cells[::max(1, len(cells) // 400)]:  # subsample big pieces
        win = [g[i + a][j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)
               if 0 <= i + a < h and 0 <= j + b < w and g[i + a][j + b] != " "]
        local.append(entropy(Counter(win).values()))
    same_runs = sum(len(m.group()) for r in g for m in re.finditer(r"([^ ])\1{2,}", r))
    return dict(
        second_comp_frac=sizes[1] / n if len(sizes) > 1 else 0.0,
        n_big_comps=sum(s >= 0.1 * n for s in sizes),
        comps_for_90=comps90,
        text_ink_frac=sum(map(len, words)) / n,
        prose_ink_frac=sum(prose) / n,
        prose_rows=sum(p > 0 for p in prose) / h,
        vowel_frac=sum(c in "aeiou" for c in letters) / len(letters) if len(letters) >= 10 else None,
        email_url=int(any(EMAIL_URL.search(r) for r in g)),
        quote_prefix_frac=quoted / max(1, sum(bool(r.strip()) for r in g)),
        interior_frac=interior / n,
        box_dim=box_dim(g),
        orient_entropy=entropy(orient.values()) if sum(orient.values()) >= 5 else None,
        straight_run_mean=sum(k for _, k in runs) / len(runs) if runs else None,
        long_line_frac=long_ink / n,
        row_period=period,
        centroid_dx=abs(cj - (w - 1) / 2) / w,
        centroid_dy=abs(ci - (h - 1) / 2) / h,
        local_entropy=sum(local) / len(local) if local else 0.0,
        same_run_frac=same_runs / n,
    )


def symmetry_metrics(g):
    def agree(a, b):
        both = [(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb) if x != " " or y != " "]
        return sum(x == y for x, y in both) / max(1, len(both))
    lr = ["".join(MIRROR_LR.get(c, c) for c in r[::-1]) for r in g]
    ud = ["".join(MIRROR_UD.get(c, c) for c in r) for r in g[::-1]]
    return dict(sym_lr=agree(g, lr), sym_ud=agree(g, ud))


GROUPS = {"size": size_metrics, "chars": char_metrics, "text": text_metrics,
          "layout": layout_metrics, "strokes": stroke_metrics, "symmetry": symmetry_metrics,
          "content": content_metrics}


def metrics(art: str) -> dict:
    g = rect(art)
    out = {}
    for fn in GROUPS.values():
        out.update(fn(g))
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def select_pieces(per_reason=2000, seed=0):
    """All kept pieces, plus up to `per_reason` random rejected pieces per reject reason."""
    proc = DATA_ROOT / "processed"
    pieces = {}
    for split in ("train", "val"):
        for line in open(proc / f"{split}.jsonl"):
            r = json.loads(line)
            pieces[piece_key(r["art"])] = dict(status="kept", split=split, **_meta(r))
    by_reason = {}
    for line in open(proc / "rejected.jsonl"):
        r = json.loads(line)
        by_reason.setdefault(r["reason"], []).append(r)
    rng = random.Random(seed)
    for reason, recs in sorted(by_reason.items()):
        for r in rng.sample(recs, min(per_reason, len(recs))):
            pieces.setdefault(piece_key(r["art"]), dict(status=reason, split="", **_meta(r)))
    return pieces


def _meta(r):
    return dict(art=r["art"], source=r["source"], category=r["category"],
                has_title=bool((r.get("title") or "").strip()))


def _score(item):
    key, art = item
    return dict(key=key, **metrics(art))


def main(per_reason, workers):
    out = DATA_ROOT / "quality"
    out.mkdir(exist_ok=True)
    pieces = select_pieces(per_reason)
    with open(out / "pieces.jsonl", "w") as fh:
        fh.writelines(json.dumps(dict(key=k, **p)) + "\n" for k, p in pieces.items())
    with Pool(workers) as pool, open(out / "metrics.jsonl", "w") as fh:
        for i, row in enumerate(pool.imap(_score, ((k, p["art"]) for k, p in pieces.items()),
                                          chunksize=200)):
            fh.write(json.dumps(row) + "\n")
            if i % 20000 == 0:
                print(f"{i}/{len(pieces)}", flush=True)
    print(f"wrote {len(pieces)} pieces to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_reason", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.per_reason, a.workers)
