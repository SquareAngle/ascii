"""Which quality heuristics matter? Redundancy, separation, and how many are needed.

    python -m artscii.data.quality_analyze [--labels LABELS_JSONL ...]

Reads ~/artscii_data/quality/{pieces,metrics,model_nll}.jsonl and good/bad label files
({key, good}). Writes analysis.json next to them and prints a report.

Targets (each a binary split of pieces):
  labels         hand labels, good vs bad (kept pieces only)
  kept_vs_rej    kept by clean.py vs rejected (what the current filters already do)
  curated        curated sites (asciiart.eu gallery, ascii-art.de) vs Usenet, kept only

Per metric: AUC (0.5 = useless, 1 = perfect; we report max(auc, 1-auc) and the direction).
For the labels: L1 logistic regression (how many metrics get nonzero weight), greedy
forward selection (cross-validated AUC with the best k metrics), and a depth-3 tree
(which metrics matter together, as readable rules).
"""
import argparse
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from artscii.scrape.common import DATA_ROOT

Q = DATA_ROOT / "quality"
SKIP = {"key", "fits_64x32"}
CURATED = {"asciiart_eu", "ascii_art_de"}


def load(label_files):
    pieces = {json.loads(l)["key"]: json.loads(l) for l in open(Q / "pieces.jsonl")}
    rows = {}
    for l in open(Q / "metrics.jsonl"):
        r = json.loads(l)
        rows[r["key"]] = r
    if (Q / "model_nll.jsonl").exists():
        for l in open(Q / "model_nll.jsonl"):
            r = json.loads(l)
            rows[r["key"]].update({k: v for k, v in r.items() if k != "key"})
    labels = {}
    for f in label_files:
        for l in open(f):
            r = json.loads(l)
            labels[r["key"]] = int(r["good"])
    keys = list(rows)
    names = [k for k in rows[keys[0]] if k not in SKIP]
    names += [k for k in ("model_nll_box", "model_nll_ink", "model_nll_all") if k not in names]
    X = np.array([[np.nan if rows[k].get(n) is None else rows[k][n] for n in names] for k in keys],
                 dtype=float)
    meta = [pieces[k] for k in keys]
    return keys, names, X, meta, labels


def impute(X):
    """Median-fill undefined values (e.g. model NLL for pieces that don't fit the canvas)."""
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return X


def auc_table(X, y, names):
    out = []
    for j, n in enumerate(names):
        ok = ~np.isnan(X[:, j])
        if ok.sum() < 10 or len(set(y[ok])) < 2 or np.nanstd(X[ok, j]) == 0:
            continue
        a = roc_auc_score(y[ok], X[ok, j])
        out.append(dict(metric=n, auc=round(max(a, 1 - a), 3),
                        good_when="high" if a >= 0.5 else "low", n=int(ok.sum())))
    return sorted(out, key=lambda r: -r["auc"])


def redundancy(X, names, thresh=0.85):
    rho = np.nan_to_num(np.asarray(spearmanr(impute(X)).statistic))  # nan_policy="omit" is very slow
    clusters, seen = [], set()
    for i, n in enumerate(names):
        if n in seen:
            continue
        group = [names[j] for j in range(len(names)) if abs(rho[i, j]) >= thresh]
        if len(group) > 1:
            clusters.append(group)
            seen.update(group)
    return rho, clusters


def cv_auc(X, y, cols, seed=0):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(model, X[:, cols], y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def forward_select(X, y, names, k_max=10):
    chosen, path = [], []
    for _ in range(k_max):
        best = max((j for j in range(len(names)) if j not in chosen),
                   key=lambda j: cv_auc(X, y, chosen + [j]))
        chosen.append(best)
        path.append(dict(k=len(chosen), added=names[best], cv_auc=round(cv_auc(X, y, chosen), 3)))
    path.append(dict(k=len(names), added="(all metrics)",
                     cv_auc=round(cv_auc(X, y, list(range(len(names)))), 3)))
    return path


def l1_count(X, y, names):
    res = []
    for C in (0.03, 0.1, 0.3, 1.0):
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear"))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        model.fit(X, y)
        coef = model[-1].coef_[0]
        nz = [(names[j], round(float(coef[j]), 2)) for j in np.argsort(-abs(coef)) if coef[j] != 0]
        res.append(dict(C=C, n_nonzero=len(nz), cv_auc=round(roc_auc_score(y, p), 3),
                        weights=nz))
    return res


def main(label_files):
    keys, names, X, meta, labels = load(label_files)
    kept = np.array([m["status"] == "kept" for m in meta])
    report = {}

    rho, clusters = redundancy(X[kept], names)
    report["redundant_clusters"] = clusters
    report["spearman"] = dict(names=names, rho=np.round(rho, 2).tolist())

    targets = {"kept_vs_rej": (np.ones(len(keys), bool), kept.astype(int))}
    cur = np.array([m["source"] in CURATED for m in meta])
    targets["curated"] = (kept, cur.astype(int))
    if labels:
        has = np.array([k in labels for k in keys]) & kept
        targets["labels"] = (has, np.array([labels.get(k, 0) for k in keys]))
    report["auc"] = {t: auc_table(X[m], y[m], names) for t, (m, y) in targets.items()}

    if labels:
        m, y = targets["labels"]
        Xl, yl = impute(X[m]), y[m]
        report["labels_n"] = dict(n=int(m.sum()), good=int(yl.sum()))
        report["forward"] = forward_select(Xl, yl, names)
        report["l1"] = l1_count(Xl, yl, names)
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(tree, Xl, yl, cv=cv, method="predict_proba")[:, 1]
        tree.fit(Xl, yl)
        report["tree"] = dict(cv_auc=round(roc_auc_score(yl, p), 3),
                              rules=export_text(tree, feature_names=names, decimals=3))
    (Q / "analysis.json").write_text(json.dumps(report, indent=1))
    print_report(report)


def print_report(r):
    print("== redundant clusters (|spearman| >= 0.85, kept pieces)")
    for c in r["redundant_clusters"]:
        print("  ", ", ".join(c))
    for t, rows in r["auc"].items():
        print(f"== top metrics by AUC: {t}")
        for row in rows[:15]:
            print(f"   {row['metric']:22s} {row['auc']:.3f}  good when {row['good_when']}")
    if "forward" in r:
        print(f"== labels: {r['labels_n']}")
        for row in r["forward"]:
            print(f"   k={row['k']:2d} +{row['added']:22s} cv AUC {row['cv_auc']}")
        for row in r["l1"]:
            print(f"   L1 C={row['C']}: {row['n_nonzero']} metrics, cv AUC {row['cv_auc']}")
        print(f"== depth-3 tree (cv AUC {r['tree']['cv_auc']})\n{r['tree']['rules']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=[str(Q / "labels" / "claude_labels.jsonl")])
    main(ap.parse_args().labels)
