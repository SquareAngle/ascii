"""Prepare the artscii_v2 dataset for training: clean data directories, the pieces that
still need a Claude caption, and one merged caption file.

v2 keys are the same piece_key as before, so a v2 piece whose art is unchanged keeps its
old caption. A piece whose art changed in cleaning is traced back to its old piece (same
source URL, at least half of its lines found in the old art). When only a signature or a
caption/title line was stripped, the old caption still describes the picture (the
captioning prompt already ignored signatures and text), so it is carried over. Collage
splits, trims and new pieces need a new caption.

    # 1. data dirs + caption inputs (pieces that fit --max-h x --max-w)
    python scripts/prep_v2.py prep --v2 <artscii_v2 dir> --old <old processed dir> \\
        --captions claude_all.jsonl --out <dir>
    # 2. caption <dir>/caption_input pieces listed in <dir>/todo_keys.jsonl with claude_batch.py
    # 3. one caption file for every v2 piece: old + carried over + new
    python scripts/prep_v2.py merge --v2 <artscii_v2 dir> --captions claude_all.jsonl \\
        --out <dir> --new claude_v2.jsonl

Writes, under --out:
    v2_all/{train,val}.jsonl    train_all / val_all
    v2_good/{train,val}.jsonl   train / val (p_good >= 0.5)
    caption_input/{train,val}.jsonl, todo_keys.jsonl, carried.jsonl
    captions_v2.jsonl           (merge)
The two pieces Claude refused (and any v2 piece traced to them) are left out of everything.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

REFUSED = {"01d698698d2aaa2672399e6ee5dc11cbdf6b2027", "42666c10ddeec027ad7079725dfbea1dde3e3635"}


def piece_key(art):
    return hashlib.sha1(art.replace("\n", "").replace(" ", "").encode()).hexdigest()


def art_lines(art):
    return {s for s in (x.strip() for x in art.split("\n")) if len(s) >= 2}


def read(path):
    return [json.loads(l) for l in open(path)]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def is_captioned(row):
    return not row.get("failed") and not row.get("unclear")


def prep(args):
    v2, out = Path(args.v2), Path(args.out)
    old, by_url = {}, collections.defaultdict(list)
    for s in ("train", "val"):
        for r in read(Path(args.old) / f"{s}.jsonl"):
            k = piece_key(r["art"])
            old[k] = art_lines(r["art"])
            by_url[r.get("url")].append(k)
    caps = {r["key"]: r for r in read(args.captions)}

    def trace(r):
        """Old piece this v2 piece was cleaned from, or None if it is new."""
        lines = art_lines(r["art"])
        best, score = None, 0.0
        for ok in by_url.get(r.get("url"), []) if lines else []:
            s = len(lines & old[ok]) / len(lines)
            if s > score:
                best, score = ok, s
        return best if score >= 0.5 else None

    files = {"v2_all": ("train_all", "val_all"), "v2_good": ("train", "val")}
    origin, dropped = {}, set()  # v2 key -> old key (None = new)
    for name, (tr, va) in files.items():
        for split, src in (("train", tr), ("val", va)):
            rows = []
            for r in read(v2 / f"{src}.jsonl"):
                k = r["key"]
                if k not in origin:
                    origin[k] = k if k in old else trace(r)
                if k in REFUSED or origin[k] in REFUSED:
                    dropped.add(k)
                    continue
                rows.append(r)
            write(out / name / f"{split}.jsonl", rows)
            print(f"{name}/{split}.jsonl: {len(rows)} pieces")
    print(f"left out {len(dropped)} piece(s) that are or come from a refused piece")

    fits = lambda r: r["h"] <= args.max_h and r["w"] <= args.max_w
    todo, carried, inputs = [], [], {"train": [], "val": []}
    kinds = collections.Counter()
    for split in ("train", "val"):
        for r in read(out / "v2_all" / f"{split}.jsonl"):
            if not fits(r):
                continue
            k, ok = r["key"], origin[r["key"]]
            if ok == k:
                kinds["unchanged"] += 1
                continue  # keeps its old caption (or stays unclear)
            if ok and (r.get("signature") or r.get("caption")) and ok in caps \
                    and is_captioned(caps[ok]):
                row = dict(caps[ok], key=k, h=r["h"], w=r["w"], split=r["split"],
                           title=r.get("title", ""), carried_from=ok)
                row.pop("reasoning", None)
                carried.append(row)
                kinds["carried over"] += 1
                continue
            kinds["changed, recaption" if ok else "new"] += 1
            todo.append(dict(key=k))
            inputs[split].append(r)
    for split, rows in inputs.items():
        write(out / "caption_input" / f"{split}.jsonl", rows)
    write(out / "todo_keys.jsonl", todo)
    write(out / "carried.jsonl", carried)
    print(f"fits {args.max_h}x{args.max_w}: {dict(kinds)}; {len(todo)} to caption")


def merge(args):
    out = Path(args.out)
    rows = {r["key"]: r for r in read(args.captions)}  # old captions, keyed by unchanged art
    for path in (out / "carried.jsonl", Path(args.new)):
        for r in read(path):
            rows[r["key"]] = r
    keys = {r["key"] for name in ("v2_all", "v2_good") for s in ("train", "val")
            for r in read(out / name / f"{s}.jsonl")}
    merged = [rows[k] for k in sorted(keys) if k in rows]
    write(out / "captions_v2.jsonl", merged)
    good = sum(is_captioned(r) for r in merged)
    print(f"captions_v2.jsonl: {len(merged)} of {len(keys)} v2 pieces have a row, "
          f"{good} with a usable caption")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--v2", required=True)
    p.add_argument("--old", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-h", type=int, default=32)
    p.add_argument("--max-w", type=int, default=64)
    m = sub.add_parser("merge")
    m.add_argument("--v2", required=True)
    m.add_argument("--captions", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--new", required=True)
    args = ap.parse_args()
    {"prep": prep, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
