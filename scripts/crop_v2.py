"""Rescue v2 pieces that are slightly too big for the canvas by cropping them.

For every piece larger than --max-h x --max-w, find the window of that size that keeps
the most ink (non-space characters), crop to it and trim blank edges. `loss` is the share
of the piece's ink that falls outside the window. ASCII art can't be rescaled (each
character is a glyph, not a pixel), so cropping is only worth it when `loss` is tiny:
stray marks, long rules, leftover text.

    # crops + a review page (a sample of each loss band, original and crop side by side)
    python scripts/crop_v2.py crops --data <v2prep dir>/v2_all --captions captions_v2.jsonl \\
        --out <dir>
Writes <dir>/crops.jsonl (every candidate, with loss) and <dir>/crop_review.html.
"""
import argparse
import hashlib
import html
import json
import random
from pathlib import Path

import numpy as np


def piece_key(art):
    return hashlib.sha1(art.replace("\n", "").replace(" ", "").encode()).hexdigest()


def best_window(ink, h, w):
    """(y0, x0, kept ink) of the h x w window holding the most ink."""
    H, W = ink.shape
    h, w = min(h, H), min(w, W)
    s = np.zeros((H + 1, W + 1), dtype=np.int64)
    s[1:, 1:] = ink.cumsum(0).cumsum(1)
    sums = s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]  # [H-h+1, W-w+1]
    best = sums.max()
    ys, xs = np.nonzero(sums == best)
    # among ties, the window closest to the centre
    cy, cx = (H - h) / 2, (W - w) / 2
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return int(ys[i]), int(xs[i]), int(best)


def crop(r, max_h, max_w):
    lines = r["art"].split("\n")
    W = max(map(len, lines))
    grid = np.array([list(l.ljust(W)) for l in lines])
    ink = grid != " "
    y0, x0, kept = best_window(ink, max_h, max_w)
    win = grid[y0:y0 + max_h, x0:x0 + max_w]
    rows = ["".join(row).rstrip() for row in win]
    while rows and not rows[0]:
        rows.pop(0)
    while rows and not rows[-1]:
        rows.pop()
    indent = min(len(x) - len(x.lstrip()) for x in rows if x)
    rows = [x[indent:] for x in rows]
    art = "\n".join(rows)
    total = int(ink.sum())
    out = {k: v for k, v in r.items() if k not in ("art", "key", "h", "w")}
    out.update(art=art, h=len(rows), w=max(map(len, rows)), key=piece_key(art),
               cropped_from=r["key"], crop=[y0, x0], orig_h=r["h"], orig_w=r["w"],
               lost=total - kept, loss=round((total - kept) / max(1, total), 4))
    return out


BANDS = [(0, 0.01, "lost 1% of ink or less"), (0.01, 0.03, "lost 1-3% of ink"),
         (0.03, 0.10, "lost 3-10% of ink (for comparison; not planned)")]


def review_page(crops, originals, captions, path, n, seed):
    rnd = random.Random(seed)
    sections = []
    for lo, hi, title in BANDS:
        band = [c for c in crops if lo < c["loss"] <= hi or (lo == 0 and c["loss"] == 0)]
        pick = sorted(rnd.sample(band, min(n, len(band))), key=lambda c: c["loss"])
        cards = []
        for c in pick:
            o = originals[c["cropped_from"]]
            y0, x0 = c["crop"]
            rows = []
            for y, line in enumerate(o["art"].split("\n")):
                inside = y0 <= y < y0 + 32
                cells = []
                for x, ch in enumerate(line):
                    keep = inside and x0 <= x < x0 + 64
                    e = html.escape(ch)
                    cells.append(e if keep or ch == " " else f'<b class="cut">{e}</b>')
                rows.append("".join(cells))
            cap = captions.get(c["cropped_from"])
            cap_txt = html.escape(cap["short"]) if cap and cap.get("short") else "<i>no caption</i>"
            cards.append(f"""<article class="card"><header><span>{c['loss']:.1%} lost
              ({c['lost']} chars) · {c['orig_w']}x{c['orig_h']} → {c['w']}x{c['h']}</span>
              <span>{html.escape(c['source'])} · p_good {c['p_good']:.2f} · {cap_txt}</span></header>
              <div class="pair"><figure><figcaption>original (cut-off in red)</figcaption>
              <pre>{chr(10).join(rows)}</pre></figure><figure><figcaption>crop</figcaption>
              <pre>{html.escape(c['art'])}</pre></figure></div></article>""")
        sections.append(f"<h2>{title}: {len(band):,} pieces "
                        f"({sum(c['p_good'] >= 0.5 for c in band):,} good) · showing {len(pick)}"
                        f"</h2>{''.join(cards)}")
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Crop review</title>
<style>
:root{{--paper:#f4f3ee;--ink:#1b1b1b;--muted:#6b6b66;--rule:#d8d6cf;--cut:#c0392b}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--paper:#141414;--ink:#e6e4dc;--muted:#9a988f;--rule:#2e2e2c;--cut:#ff7b6b}}}}
body{{background:var(--paper);color:var(--ink);font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;margin:0 auto;padding:24px 16px;max-width:1500px}}
h1{{font-size:18px}} h2{{font-size:15px;margin:36px 0 10px;border-bottom:1px solid var(--rule);padding-bottom:6px}}
p{{color:var(--muted);max-width:90ch}}
.card{{border-top:1px solid var(--rule);padding:10px 0}}
.card header{{display:flex;flex-wrap:wrap;gap:4px 24px;color:var(--muted)}}
.pair{{display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start}} figure{{margin:6px 0;min-width:0;max-width:100%}}
figcaption{{color:var(--muted);font-size:11px}}
pre{{font-size:10px;line-height:1.05;margin:4px 0;overflow-x:auto;max-width:100%}}
.cut{{color:var(--cut);font-weight:700}}
</style>
<h1>Crop review: v2 pieces too big for 64x32</h1>
<p>Each piece is cropped to the 64x32 window that keeps the most ink, then blank edges are trimmed.
Red characters are what the crop removes. Look for crops that cut off part of the drawing itself
(a tail, an ear, a horizon line) rather than stray marks, rules or text.</p>
{''.join(sections)}
</html>""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with train.jsonl and val.jsonl")
    ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-h", type=int, default=32)
    ap.add_argument("--max-w", type=int, default=64)
    ap.add_argument("--max-loss", type=float, default=0.10, help="keep candidates up to this")
    ap.add_argument("--n", type=int, default=150, help="review samples per band")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    originals = {}
    crops = []
    for split in ("train", "val"):
        for line in open(Path(args.data) / f"{split}.jsonl"):
            r = json.loads(line)
            if r["h"] <= args.max_h and r["w"] <= args.max_w:
                continue
            c = crop(r, args.max_h, args.max_w)
            if c["loss"] <= args.max_loss and c["h"] > 0:
                originals[r["key"]] = r
                crops.append(c)
    with open(out / "crops.jsonl", "w") as fh:
        for c in crops:
            fh.write(json.dumps(c) + "\n")
    caps = {}
    for line in open(args.captions):
        r = json.loads(line)
        if not r.get("failed") and not r.get("unclear"):
            caps[r["key"]] = r
    review_page(crops, originals, caps, out / "crop_review.html", args.n, args.seed)
    for lo, hi, title in BANDS:
        band = [c for c in crops if lo < c["loss"] <= hi or (lo == 0 and c["loss"] == 0)]
        print(f"{title}: {len(band)} pieces, {sum(c['p_good'] >= 0.5 for c in band)} good, "
              f"{sum(c['cropped_from'] in caps for c in band)} with a caption on the original")
    print(out / "crop_review.html")


if __name__ == "__main__":
    main()
