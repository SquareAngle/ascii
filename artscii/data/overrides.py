"""Turn good/bad overrides from the Quality Score page into a label file for quality_score.

The page stores one document per piece in its `overrides` collection: id = piece key
(sha1 of the signature-stripped art in processed_v2), {good: 0|1, by: user id, at: ms}.
Export them as JSON files (one per document) into a folder, then:

    python -m artscii.data.overrides EXPORT_DIR      # -> quality/labels/overrides.jsonl
    python -m artscii.data.quality_score             # refit with the overrides, re-score
    python -m artscii.data.score_viewer              # rebuild the page
"""
import argparse
import json
from pathlib import Path

from artscii.data.quality import piece_key
from artscii.data.quality_score import Q
from artscii.scrape.common import DATA_ROOT


def main(export_dir, data):
    docs = {}
    for f in Path(export_dir).rglob("*.json"):
        d = json.loads(f.read_text())
        d = d.get("data", d)  # tolerate {id, data: {...}} wrappers
        if d.get("good") in (0, 1):
            docs[f.stem] = d
    art = {}
    for split in ("train", "val"):
        for l in open(DATA_ROOT / data / f"{split}.jsonl"):
            r = json.loads(l)
            k = piece_key(r["art"])
            if k in docs:
                art[k] = r["art"]
    for l in open(Q / "pieces.jsonl"):  # labelled pieces outside processed_v2
        r = json.loads(l)
        if r["key"] in docs and r["key"] not in art:
            art[r["key"]] = r["art"]
    out = Q / "labels" / "overrides.jsonl"
    with open(out, "w") as fh:
        for k, d in docs.items():
            if k in art:
                fh.write(json.dumps(dict(key=k, good=int(d["good"]), by=d.get("by"), art=art[k])) + "\n")
    missing = len(docs) - len(art)
    print(f"{len(art)} overrides -> {out}" + (f" ({missing} keys not found)" if missing else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--data", default="processed_v2")
    a = ap.parse_args()
    main(a.export_dir, a.data)
