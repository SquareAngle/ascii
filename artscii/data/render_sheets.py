"""Render pieces as numbered contact sheets (PNG), for labelling by eye rather than as text.

Each sheet is a 4x3 grid; a tile shows only the piece's number and its rendering (no
source, title or kept/rejected status, so the label isn't biased by them).

    python -m artscii.data.render_sheets SAMPLE_JSONL OUT_DIR
    # SAMPLE_JSONL rows: {i, key, art, ...}  ->  OUT_DIR/sheet_000.png, sheet_012.png, ...
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf"
CELL_W, CELL_H = 8.43, 17  # DejaVu Sans Mono at 14 px
TILE, COLS, ROWS = 400, 4, 3


def render(art: str, font) -> Image.Image:
    lines = art.split("\n")
    w = max(1, max(map(len, lines)))
    im = Image.new("L", (int(w * CELL_W) + 16, len(lines) * CELL_H + 16), 255)
    d = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        d.text((8, 8 + i * CELL_H), line, font=font, fill=0)
    return im


def sheets(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    font, label = ImageFont.truetype(FONT, 14), ImageFont.truetype(BOLD, 22)
    per = COLS * ROWS
    for s in range(0, len(rows), per):
        sheet = Image.new("L", (COLS * TILE, ROWS * TILE), 200)
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(rows[s:s + per]):
            x, y = (j % COLS) * TILE, (j // COLS) * TILE
            im = render(r["art"], font)
            im.thumbnail((TILE - 8, TILE - 36))
            sheet.paste(Image.new("L", (TILE - 4, TILE - 4), 255), (x + 2, y + 2))
            sheet.paste(im, (x + 4, y + 32))
            d.text((x + 8, y + 4), str(r["i"]), font=label, fill=0)
        sheet.save(out_dir / f"sheet_{rows[s]['i']:04d}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    sheets([json.loads(l) for l in open(a.sample)], Path(a.out_dir))
