"""Build the quality viewer: one self-contained HTML page with a sample of pieces, their
metrics, hand labels and the analysis summary, for picking keep-ranges by eye.

    python -m artscii.data.quality_viewer [--kept 7000 --rejected 1500 --tails 40]
    # -> ~/artscii_data/quality/viewer.html (publish it as a private artifact)

Sample: random kept and rejected pieces, plus the top/bottom `tails` kept pieces of every
metric (so extremes are always visible), plus every hand-labelled piece.
"""
import argparse
import json
import random
from pathlib import Path

from artscii.data.quality import GROUPS
from artscii.scrape.common import DATA_ROOT

Q = DATA_ROOT / "quality"
TEMPLATE = Path(__file__).with_name("quality_viewer.html")

DESCRIBE = {
    "h": "rows", "w": "columns", "ink": "non-space characters", "aspect": "width / height",
    "blank_frac": "share of the bounding box that is blank",
    "n_unique": "distinct non-space characters",
    "char_entropy": "entropy of the character histogram (bits)",
    "top_char_frac": "share of the most common character",
    "alpha_frac": "letters / ink", "upper_frac": "capitals / ink", "digit_frac": "digits / ink",
    "punct_dot_frac": ".,:; / ink", "quote_frac": "quotes and backticks / ink",
    "slash_frac": "/ and \\ / ink", "vert_frac": "| and ! / ink", "horiz_frac": "_-=~ / ink",
    "curve_frac": "brackets and parens / ink", "stroke_frac": "line characters / ink",
    "heavy_frac": "dark ramp characters (@#%8MWB…) / ink",
    "max_alpha_window": "most letters in any 10-cell window of a row",
    "text_rows": "share of rows with 6+ letters in a 10-cell window",
    "max_word_len": "longest run of letters", "n_words": "runs of 3+ letters",
    "max_digit_window": "most digits in any 10-cell window",
    "signature_like": "1 if a 2-6 letter word touches the edge (a signature)",
    "left_align_frac": "share of rows starting at column 0",
    "row_len_std": "spread of row lengths / width (ragged right edge)",
    "row_density_std": "spread of per-row ink share", "col_density_std": "spread of per-column ink share",
    "full_rows_frac": "rows at least 90% inked", "edge_ink_frac": "share of the box border inked",
    "enclosed_blank_frac": "blank cells enclosed by ink / box area (insides of outlines)",
    "unique_row_frac": "distinct rows / rows", "dup_row_frac": "non-empty rows repeated elsewhere",
    "max_run_frac": "longest run of one character in a row / width",
    "max_row_gap": "widest internal band of blank rows", "max_col_gap": "widest internal band of blank columns",
    "compress_ratio": "zlib size / raw size (low = repetitive)",
    "n_components": "connected groups of ink (8-neighbour)",
    "largest_comp_frac": "share of ink in the largest connected group",
    "isolated_frac": "ink cells with no inked neighbour", "mean_neighbors": "inked neighbours per ink cell",
    "stroke_continuity": "stroke characters whose line continues into a neighbour",
    "h_transition_frac": "adjacent ink pairs that differ", "bigram_entropy": "entropy of adjacent ink pairs",
    "sym_lr": "agreement with its mirror image", "sym_ud": "agreement with its upside-down image",
    "model_nll_box": "model loss per box cell (sweep_large; fits 64x32 only)",
    "model_nll_ink": "model loss per ink cell", "model_nll_all": "model loss per canvas cell",
}
GROUP_OF = {"size": "Size", "chars": "Character mix", "text": "Text", "layout": "Layout and fill",
            "strokes": "Strokes and connectivity", "symmetry": "Symmetry"}


def groups():
    """Metric names per group, read off each group function's output on a tiny piece."""
    demo = ["/\\", "\\/"]
    out = [dict(name=GROUP_OF[g], metrics=[n for n in fn(demo) if n in DESCRIBE])
           for g, fn in GROUPS.items()]
    out.append(dict(name="Model", metrics=["model_nll_box", "model_nll_ink", "model_nll_all"]))
    return out


def compact(v):
    if isinstance(v, float):
        return float(f"{v:.4g}")
    return v


def main(n_kept, n_rej, tails, seed=0):
    pieces = {r["key"]: r for r in map(json.loads, open(Q / "pieces.jsonl"))}
    mets = {r["key"]: r for r in map(json.loads, open(Q / "metrics.jsonl"))}
    for r in map(json.loads, open(Q / "model_nll.jsonl")):
        mets[r["key"]].update(r)
    labels = {}
    lab_file = Q / "labels" / "claude_labels.jsonl"
    if lab_file.exists():
        labels = {r["key"]: r["good"] for r in map(json.loads, open(lab_file))}
    rng = random.Random(seed)
    kept = [k for k, p in pieces.items() if p["status"] == "kept"]
    rej = [k for k, p in pieces.items() if p["status"] != "kept"]
    chosen = set(rng.sample(kept, n_kept)) | set(rng.sample(rej, n_rej)) | set(labels)
    names = [n for g in groups() for n in g["metrics"]]
    for n in names:  # tails of every metric among kept pieces
        vals = sorted((mets[k][n], k) for k in kept if mets[k].get(n) is not None)
        chosen.update(k for _, k in vals[:tails] + vals[-tails:])
    keys = sorted(chosen)
    statuses = sorted({pieces[k]["status"] for k in keys})
    sources = sorted({pieces[k]["source"] for k in keys})
    data = dict(
        names=names, groups=groups(), describe=DESCRIBE,
        total_kept=len(kept), total=len(pieces), statuses=statuses, sources=sources,
        key=keys, art=[pieces[k]["art"] for k in keys],
        status=[statuses.index(pieces[k]["status"]) for k in keys],
        source=[sources.index(pieces[k]["source"]) for k in keys],
        category=[pieces[k]["category"][:60] for k in keys],
        fits=[int(mets[k]["fits_64x32"]) for k in keys],
        claude=[labels.get(k, -1) for k in keys],
        m={n: [compact(mets[k].get(n)) for k in keys] for n in names},
        analysis=json.loads((Q / "analysis.json").read_text()) if (Q / "analysis.json").exists() else {},
    )
    data["analysis"].pop("spearman", None)
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    html = TEMPLATE.read_text().replace("/*DATA*/null", blob)
    out = Q / "viewer.html"
    out.write_text(html)
    print(f"{len(keys)} pieces, {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept", type=int, default=7000)
    ap.add_argument("--rejected", type=int, default=1500)
    ap.add_argument("--tails", type=int, default=40)
    a = ap.parse_args()
    main(a.kept, a.rejected, a.tails)
