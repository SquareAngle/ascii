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

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from artscii.data.quality import GROUPS
from artscii.data.quality_score import FEATURES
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
    "second_comp_frac": "share of ink in the second-largest group (a second drawing?)",
    "n_big_comps": "groups holding 10%+ of the ink", "comps_for_90": "groups needed to cover 90% of ink",
    "text_ink_frac": "share of ink in word-like runs (Word, word, WORD)",
    "prose_ink_frac": "share of ink in runs of 3+ words", "prose_rows": "share of rows with 3+ words in a row",
    "vowel_frac": "vowels / letters in 3+ letter runs (~0.4 for real text)",
    "email_url": "1 if an email address or URL appears", "quote_prefix_frac": "rows starting '> ' (quoted email)",
    "interior_frac": "ink cells surrounded by ink on 4 sides (solid fill)",
    "box_dim": "box-counting dimension of the ink (1 = lines, 2 = fill)",
    "orient_entropy": "entropy of / \\ | _ - usage (varied line directions)",
    "straight_run_mean": "mean length of straight lines of one stroke character",
    "long_line_frac": "ink in straight lines spanning half the box (frames, dividers)",
    "row_period": "strongest repetition of the row-density profile (tiling)",
    "centroid_dx": "horizontal offset of the ink's centre of mass", "centroid_dy": "vertical offset of the centre of mass",
    "local_entropy": "mean character entropy in 3x3 neighbourhoods (texture)",
    "same_run_frac": "ink in runs of 3+ identical characters",
    "pred_good": "P(good) from the quality_score model (7 content metrics), fit to all labels"
                 " (out-of-fold for labelled pieces)",
}
# one metric per row of the top-AUC table in the first analysis report
PRED_METRICS = FEATURES  # the same model artscii.data.quality_score uses
GROUP_OF = {"size": "Size", "chars": "Character mix", "text": "Text", "layout": "Layout and fill",
            "strokes": "Strokes and connectivity", "symmetry": "Symmetry",
            "content": "Content (added later)"}


def groups():
    """Metric names per group, read off each group function's output on a tiny piece."""
    demo = ["/\\", "\\/"]
    out = [dict(name=GROUP_OF[g], metrics=[n for n in fn(demo) if n in DESCRIBE])
           for g, fn in GROUPS.items()]
    out.append(dict(name="Model", metrics=["model_nll_box", "model_nll_ink", "model_nll_all"]))
    out.append(dict(name="Prediction", metrics=["pred_good"]))
    return out


def predict(mets, labels, keys):
    """P(good) for `keys` from a 4-metric logistic regression fit on the labelled kept pieces.
    Labelled pieces get out-of-fold predictions, so their errors are honest."""
    feats = lambda ks: np.nan_to_num(np.array([[mets[k][n] for n in PRED_METRICS] for k in ks], float))
    lk = [k for k in labels if k in mets]
    Xl, yl = feats(lk), np.array([labels[k] for k in lk])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    oof = cross_val_predict(model, Xl, yl, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                            method="predict_proba")[:, 1]
    model.fit(Xl, yl)
    p = dict(zip(keys, model.predict_proba(feats(keys))[:, 1]))
    p.update(zip(lk, oof))
    coef = dict(zip(PRED_METRICS, np.round(model[-1].coef_[0], 2).tolist()))
    return p, coef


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
    for f in ("claude_image_labels.jsonl", "claude_image_labels2.jsonl"):  # labelled from images
        labels.update({r["key"]: r["good"] for r in map(json.loads, open(Q / "labels" / f))})
    labels = {k: v for k, v in labels.items() if k in pieces}
    rng = random.Random(seed)
    kept = [k for k, p in pieces.items() if p["status"] == "kept"]
    rej = [k for k, p in pieces.items() if p["status"] != "kept"]
    chosen = set(rng.sample(kept, n_kept)) | set(rng.sample(rej, n_rej)) | set(labels)
    names = [n for g in groups() for n in g["metrics"]]
    for n in names:  # tails of every metric among kept pieces
        vals = sorted((mets[k][n], k) for k in kept if mets[k].get(n) is not None)
        chosen.update(k for _, k in vals[:tails] + vals[-tails:])
    keys = sorted(chosen)
    pred, coef = predict(mets, labels, keys) if labels else ({}, {})
    for k in keys:
        mets[k]["pred_good"] = pred.get(k)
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
    data["analysis"]["pred"] = dict(metrics=PRED_METRICS, coef_standardized=coef)
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    html = TEMPLATE.read_text().replace("/*DATA*/null", blob)
    out = Q / "viewer.html"
    out.write_text(html)
    print(f"{len(keys)} pieces, {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept", type=int, default=7000)
    ap.add_argument("--rejected", type=int, default=1500)
    ap.add_argument("--tails", type=int, default=25)
    a = ap.parse_args()
    main(a.kept, a.rejected, a.tails)
