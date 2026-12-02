"""Score every kept piece of a cleaned dataset with the quality model, and mark which pass.

The model is a logistic regression on 12 non-redundant metrics (FEATURES), fit to all
good/bad label files. Labelled pieces get signatures and captions stripped first, like the data
they score. Nothing is dropped: the output lists every kept piece with its P(good) so the
threshold can change later without re-running anything.

    python -m artscii.data.quality_score [--data processed_v2] [--threshold 0.5]
    # -> ~/artscii_data/<data>/quality.jsonl  {key, source, p_good, pass, features}
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from artscii.data.captions import strip_captions
from artscii.data.clean import trim
from artscii.data.quality import metrics, piece_key
from artscii.data.signatures import strip_signatures
from artscii.scrape.common import DATA_ROOT

Q = DATA_ROOT / "quality"
# Later files win. overrides.jsonl: good/bad overrides pulled from the Quality Score page
# (rows carry their own art, since they are keyed by signature-stripped processed_v2 pieces).
LABELS = ["claude_image_labels.jsonl", "claude_image_labels2.jsonl", "claude_image_labels3.jsonl",
          "claude_image_labels4.jsonl", "claude_image_labels5.jsonl",
          "sahir_labels.jsonl", "overrides.jsonl"]
# Forward selection plus one pick per signal, dropping any metric with |rho| > 0.75 to one
# already chosen (signature-stripped labels, CV AUC 0.856 = all 67 metrics).
FEATURES = ["left_align_frac", "largest_comp_frac", "aspect", "blank_frac", "n_words",
            "bigram_entropy", "row_len_std", "row_period", "orient_entropy",
            "enclosed_blank_frac", "h", "edge_ink_frac"]


def features(m: dict) -> list[float]:
    return [np.nan if m.get(n) is None else m[n] for n in FEATURES]


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _strip(art: str) -> str:
    """Clean a labelled piece like clean.py cleans the data: no signature, no captions."""
    lines, _ = strip_signatures(art.split("\n"), trim)
    lines, _ = strip_captions(lines, trim) if lines else (lines, [])
    return "\n".join(lines)


def _labelled_row(item):
    art = _strip(item)
    return art, (metrics(art) if art else None)


def labelled(workers=12):
    """Every labelled piece, signature-stripped: list of {key, art, metrics, good, labeller}."""
    art = {r["key"]: r["art"] for r in map(json.loads, open(Q / "pieces.jsonl"))}
    for f in (Q / "labels").glob("sample*.jsonl"):
        for r in map(json.loads, open(f)):
            art.setdefault(r["key"], r["art"])
    labels = {}
    for f in LABELS:  # later files win (Sahir's labels, then page overrides)
        if not (Q / "labels" / f).exists():
            continue
        who = "Sahir" if f.startswith("sahir") else "Override" if f.startswith("overrides") else "Claude"
        for r in map(json.loads, open(Q / "labels" / f)):
            labels[r["key"]] = (int(r["good"]), who)
            if "art" in r:
                art[r["key"]] = r["art"]
    keys = [k for k in labels if k in art]
    with Pool(workers) as pool:
        rows = pool.map(_labelled_row, [art[k] for k in keys], chunksize=50)
    return [dict(key=k, art=a, metrics=m, good=labels[k][0], labeller=labels[k][1])
            for k, (a, m) in zip(keys, rows) if a]


def design(rows):
    return np.nan_to_num(np.array([features(r["metrics"]) for r in rows], float))


def fit(rows=None):
    rows = rows or labelled()
    return model().fit(design(rows), [r["good"] for r in rows])


def out_of_fold(rows):
    """P(good) for each labelled piece from a model that never saw it (5-fold)."""
    y = np.array([r["good"] for r in rows])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(model(), design(rows), y, cv=cv, method="predict_proba")[:, 1]


def _row(r):
    return piece_key(r["art"]), r["source"], features(metrics(r["art"]))


def main(data, threshold, workers):
    m = fit(labelled(workers))
    recs = [json.loads(l) for split in ("train", "val") for l in open(DATA_ROOT / data / f"{split}.jsonl")]
    with Pool(workers) as pool:
        rows = pool.map(_row, recs, chunksize=200)
    X = np.nan_to_num(np.array([f for _, _, f in rows], float))
    p = m.predict_proba(X)[:, 1]
    with open(DATA_ROOT / data / "quality.jsonl", "w") as fh:
        for (key, source, f), pg in zip(rows, p):
            fh.write(json.dumps(dict(key=key, source=source, p_good=round(float(pg), 4),
                                     **{"pass": bool(pg >= threshold)},
                                     features={n: (None if v != v else round(v, 4))
                                               for n, v in zip(FEATURES, f)})) + "\n")
    print(f"{len(rows)} pieces, {int((p >= threshold).sum())} pass (P(good) >= {threshold})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed_v2")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    main(a.data, a.threshold, a.workers)
