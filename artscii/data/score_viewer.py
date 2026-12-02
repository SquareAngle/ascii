"""Build the Quality Score page: the 12-metric classifier on signature-cleaned processed_v2.

Shows P(good) and the predicted good/bad for a random sample of the dataset, and for every
labelled piece its label next to an out-of-fold prediction (from a model that never saw it).

    python -m artscii.data.quality_score            # first: writes processed_v2/quality.jsonl
    python -m artscii.data.score_viewer [--random 7000]
    # -> ~/artscii_data/quality/score_viewer.html (publish it as an artifact)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from artscii.data.quality import piece_key
from artscii.data.quality_score import FEATURES, Q, design, fit, labelled, out_of_fold
from artscii.scrape.common import DATA_ROOT

TEMPLATE = Path(__file__).with_name("score_viewer.html")
THRESHOLD = 0.5
# One plain sentence per metric, and whether high values mean good.
EXPLAIN = {
    "left_align_frac": "Share of rows that start at the left margin. Prose and lists are left-aligned; drawings start at different columns.",
    "largest_comp_frac": "Share of the ink in the biggest connected shape. One drawing, not a collage or scattered bits.",
    "aspect": "Width divided by height. Very wide, flat pieces are usually banners, dividers or signature lines.",
    "blank_frac": "Share of the bounding box that is empty. Airy line drawings beat dense fills.",
    "n_words": "Number of 3+ letter words. Lots of words means text, not art.",
    "bigram_entropy": "How varied the pairs of neighbouring characters are. Low means repetitive fills or patterns (##### or =-=-=-).",
    "row_len_std": "How much row lengths vary. Paragraphs have a ragged right edge.",
    "row_period": "How strongly the ink pattern repeats every few rows. A weak signal on these labels.",
    "orient_entropy": "How evenly the strokes spread across directions (/ \\ | -). Drawings use many; banners and frames use one.",
    "enclosed_blank_frac": "Share of blank cells fully enclosed by ink, like the inside of a head or a wheel. Outlines enclose space; text doesn't.",
    "h": "Number of rows. Enforces the 'tiny is bad' rule.",
    "edge_ink_frac": "How much of the bounding box's border has ink. High means the piece sits in a frame, box or table.",
}
# Short phrases for the "why" breakdown: what a high / low value means.
PHRASE = {
    "left_align_frac": ("many rows start at the left margin, like text", "rows start at varied columns"),
    "largest_comp_frac": ("most ink is one connected shape", "the ink is split into separate pieces"),
    "aspect": ("wide and flat", "compact, not very wide"),
    "blank_frac": ("airy, lots of empty space", "densely filled"),
    "n_words": ("contains several words", "few or no words"),
    "bigram_entropy": ("varied characters", "repetitive characters"),
    "row_len_std": ("ragged row lengths, like a paragraph", "even row lengths"),
    "row_period": ("rows repeat in a pattern", "no repeating row pattern"),
    "orient_entropy": ("strokes go in many directions", "strokes mostly go one way"),
    "enclosed_blank_frac": ("outlines enclose space", "little enclosed space"),
    "h": ("tall", "short (few rows)"),
    "edge_ink_frac": ("ink along the border, like a frame", "little ink on the border"),
}
GROUP = {"left_align_frac": "text", "n_words": "text", "row_len_std": "text",
         "largest_comp_frac": "one drawing", "orient_entropy": "one drawing",
         "enclosed_blank_frac": "one drawing", "bigram_entropy": "texture", "row_period": "texture",
         "aspect": "shape & size", "h": "shape & size", "blank_frac": "shape & size",
         "edge_ink_frac": "shape & size"}


def load_dataset(data):
    recs = {}
    for split in ("train", "val"):
        for l in open(DATA_ROOT / data / f"{split}.jsonl"):
            r = json.loads(l)
            recs[piece_key(r["art"])] = r
    scores = {r["key"]: r for r in map(json.loads, open(DATA_ROOT / data / "quality.jsonl"))}
    return recs, scores


def label_meta():
    """Source/category/status of labelled pieces, from the metrics sample and label samples."""
    meta = {}
    for f in (Q / "labels").glob("sample*.jsonl"):
        for r in map(json.loads, open(f)):
            meta[r["key"]] = dict(source=r.get("source", ""), status=r.get("status", ""))
    for l in open(Q / "pieces.jsonl"):
        r = json.loads(l)
        meta.setdefault(r["key"], {}).update(source=r["source"], category=r.get("category", ""),
                                             status=r["status"])
    return meta


def main(data, n_random, seed):
    recs, scores = load_dataset(data)
    rows = labelled()
    m = fit(rows)
    y = np.array([r["good"] for r in rows])
    oof = out_of_fold(rows)
    X = design(rows)
    pred = oof >= THRESHOLD
    tp = int((pred & (y == 1)).sum())
    summary = dict(
        n_pieces=len(scores), n_pass=sum(s["pass"] for s in scores.values()), threshold=THRESHOLD,
        n_labels=len(rows), n_good=int(y.sum()),
        n_sahir=sum(r["labeller"] == "Sahir" for r in rows),
        cv_auc=round(roc_auc_score(y, oof), 3),
        accuracy=round(float((pred == y).mean()), 3),
        precision=round(tp / max(1, pred.sum()), 3), recall=round(tp / max(1, y.sum()), 3))
    lr = m.named_steps["logisticregression"]
    sc = m.named_steps["standardscaler"]
    feats = np.array([[np.nan if v is None else v for v in s["features"].values()] for s in scores.values()], float)
    model_info = dict(intercept=round(float(lr.intercept_[0]), 4),
                      mean=[round(float(v), 5) for v in sc.mean_], scale=[round(float(v), 5) for v in sc.scale_],
                      coef=[round(float(v), 5) for v in lr.coef_[0]],
                      median=[round(float(v), 3) for v in np.nanmedian(feats, axis=0)])
    metrics_info = []
    for j, n in enumerate(FEATURES):
        a = roc_auc_score(y, X[:, j])
        metrics_info.append(dict(name=n, group=GROUP[n], explain=EXPLAIN[n], phrase=PHRASE[n],
                                 auc=round(max(a, 1 - a), 3), good_when="high" if a >= 0.5 else "low",
                                 weight=round(float(lr.coef_[0][j]), 3)))
    by_source = {}
    for s in scores.values():
        b = by_source.setdefault(s["source"], [0, 0])
        b[0] += 1
        b[1] += s["pass"]
    summary["by_source"] = {k: dict(n=v[0], pass_rate=round(v[1] / v[0], 3))
                            for k, v in sorted(by_source.items(), key=lambda kv: -kv[1][1] / kv[1][0])}

    pieces = []
    meta = label_meta()
    lab_keys = set()
    for r, p in zip(rows, oof):
        k = piece_key(r["art"])
        lab_keys.add(k)
        d = recs.get(k)
        mm = meta.get(r["key"], {})
        pieces.append(dict(key=k, art=r["art"], p=round(float(p), 3), label=r["good"], by=r["labeller"],
                           source=(d or mm).get("source", ""),
                           category=(d or mm).get("category", ""),
                           sig=(d or {}).get("signature", ""), in_data=d is not None,
                           f=[None if v is None else round(v, 3) for v in map(r["metrics"].get, FEATURES)]))
    pool = [k for k in scores if k not in lab_keys and k in recs]
    random.Random(seed).shuffle(pool)
    for k in pool[:n_random]:
        d, s = recs[k], scores[k]
        pieces.append(dict(key=k, art=d["art"], p=s["p_good"], label=None, by="", source=d["source"],
                           category=d["category"], sig=d.get("signature", ""), in_data=True,
                           f=[s["features"][n] for n in FEATURES]))
    # columnar to keep the page small
    sources = sorted({p["source"] for p in pieces})
    cols = dict(
        key=[p["key"] for p in pieces], art=[p["art"] for p in pieces], p=[p["p"] for p in pieces],
        label=[-1 if p["label"] is None else p["label"] for p in pieces],
        by=[{"Sahir": "S", "Claude": "C", "Override": "O"}.get(p["by"], "") for p in pieces],
        src=[sources.index(p["source"]) for p in pieces], cat=[p["category"] for p in pieces],
        sig=[p["sig"] for p in pieces], in_data=[int(p["in_data"]) for p in pieces],
        f=[p["f"] for p in pieces])
    payload = dict(summary=summary, metrics=metrics_info, model=model_info, sources=sources, pieces=cols)
    html = TEMPLATE.read_text().replace("__DATA__", json.dumps(payload).replace("<", "\\u003c"))
    out = Q / "score_viewer.html"
    out.write_text(html)
    print(json.dumps(summary, indent=1))
    print(f"{len(pieces)} pieces ({len(rows)} labelled), {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed_v2")
    ap.add_argument("--random", type=int, default=7000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.data, a.random, a.seed)
