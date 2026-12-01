"""Score every kept piece of a cleaned dataset with the quality model, and mark which pass.

The model is a logistic regression on a few non-redundant content metrics (FEATURES),
fit to all good/bad label files. Nothing is dropped: the output lists every kept piece
with its P(good) so the threshold can change later without re-running anything.

    python -m artscii.data.quality_score [--data processed_v2] [--threshold 0.5]
    # -> ~/artscii_data/<data>/quality.jsonl  {key, source, p_good, pass}
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from artscii.data.quality import metrics, piece_key
from artscii.scrape.common import DATA_ROOT

Q = DATA_ROOT / "quality"
LABELS = ["claude_image_labels.jsonl", "claude_image_labels2.jsonl", "claude_image_labels3.jsonl",
          "claude_image_labels4.jsonl", "claude_image_labels5.jsonl",
          "sahir_labels.jsonl"]
FEATURES = ["left_align_frac", "largest_comp_frac", "bigram_entropy", "blank_frac",
            "row_len_std", "row_period", "n_words"]  # content-only forward selection, k=7


def features(m: dict) -> list[float]:
    return [np.nan if m.get(n) is None else m[n] for n in FEATURES]


def fit():
    mets = {r["key"]: r for r in map(json.loads, open(Q / "metrics.jsonl"))}
    labels = {}
    for f in LABELS:  # later files win (Sahir's labels last)
        for r in map(json.loads, open(Q / "labels" / f)):
            labels[r["key"]] = int(r["good"])
    for f in (Q / "labels").glob("sample*.jsonl"):  # labelled pieces outside metrics.jsonl
        for r in map(json.loads, open(f)):
            if r["key"] in labels and r["key"] not in mets:
                mets[r["key"]] = metrics(r["art"])
    keys = [k for k in labels if k in mets]
    X = np.nan_to_num(np.array([features(mets[k]) for k in keys], float))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(
        X, [labels[k] for k in keys])


def _row(r):
    return piece_key(r["art"]), r["source"], features(metrics(r["art"]))


def main(data, threshold, workers):
    model = fit()
    recs = [json.loads(l) for split in ("train", "val") for l in open(DATA_ROOT / data / f"{split}.jsonl")]
    with Pool(workers) as pool:
        rows = pool.map(_row, recs, chunksize=200)
    p = model.predict_proba(np.nan_to_num(np.array([f for _, _, f in rows], float)))[:, 1]
    with open(DATA_ROOT / data / "quality.jsonl", "w") as fh:
        for (key, source, _), pg in zip(rows, p):
            fh.write(json.dumps(dict(key=key, source=source, p_good=round(float(pg), 4),
                                     **{"pass": bool(pg >= threshold)})) + "\n")
    print(f"{len(rows)} pieces, {int((p >= threshold).sum())} pass (P(good) >= {threshold})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed_v2")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    main(a.data, a.threshold, a.workers)
