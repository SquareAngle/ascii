"""Build the pretraining mix: hand-drawn v2 pieces (with crops) + converted sketches
(THINGS, ABO, COCO, QuickDraw, CommonSketch), and the caption inputs for the sketches.

Converted pieces come in up to three sizes per source drawing (variant original / random1 /
random2, sharing a `url`). The val split is taken by drawing, so no drawing is in both
splits. ABO, COCO, QuickDraw and CommonSketch keep all their sizes; THINGS keeps one random
size per drawing, and only as many drawings as bring the converted share of the training
pieces to --sketch-share (drawings picked round-robin over categories, so every category
stays in).

Each drawing is captioned once, on its 40-column `original` size (or the first size kept
if that one was rejected); the captions apply to all its sizes, with --tag prefixed to
every level, so the model learns the converted style as something a prompt asks for.

    python scripts/prep_mix.py prep --hand <dir with v2c_all, v2c_good> --sketch <dir with
        the five *_dataset dirs> --out <dir>
    # caption <out>/caption_input (keys in <out>/todo_keys.jsonl) with claude_batch.py, then
    python scripts/prep_mix.py merge --captions captions_v2c.jsonl --out <dir> \\
        --new claude_sketch.jsonl

Writes, under --out:
    mix/train.jsonl      v2c_all train + converted train
    mix/val.jsonl        v2c_all val (hand-drawn; same as the v2 runs' v2_all val)
    mix/val_sketch.jsonl converted val
    caption_input/{train,val}.jsonl, todo_keys.jsonl, siblings.json (captioned key -> keys)
    captions_mix.jsonl   (merge) hand-drawn captions + tagged sketch captions
"""
import argparse
import collections
import json
import random
from pathlib import Path

SOURCES = ["things_dataset_v2", "abo_dataset", "coco_dataset", "quickdraw_dataset",
           "commonsketch_dataset"]
ONE_SIZE = {"things_dataset_v2"}  # one random size per drawing, and pruned to the share
VARIANTS = ["original", "random1", "random2"]


def read(path):
    return [json.loads(l) for l in open(path)]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def prep(args):
    rnd = random.Random(args.seed)
    out, hand = Path(args.out), Path(args.hand)
    caps_key = {}  # piece key -> captions key from the source caption file
    hand_train = read(hand / "v2c_all" / "train.jsonl")
    n_hand = sum(r["h"] <= 32 and r["w"] <= 64 for r in hand_train)

    drawings = {}  # source -> {url: [pieces]}
    for src in SOURCES:
        art = read(Path(args.sketch) / src / "ascii.jsonl")
        keys = [c["key"] for c in read(Path(args.sketch) / src / "captions.jsonl")]
        by = collections.defaultdict(list)
        for r, k in zip(art, keys):
            r = dict(r, key=k, dataset=src)
            by[r["url"]].append(r)
        drawings[src] = by

    def split_urls(by):
        urls = sorted(by)
        rnd.shuffle(urls)
        n_val = max(1, round(len(urls) * args.val_frac))
        return set(urls[n_val:]), set(urls[:n_val])

    train, val, fixed = [], [], 0
    things_train_urls = None
    for src in SOURCES:
        by = drawings[src]
        tr, va = split_urls(by)
        for split, urls in (("train", tr), ("val", va)):
            for u in sorted(urls):
                pieces = sorted(by[u], key=lambda r: VARIANTS.index(r["variant"]))
                if src in ONE_SIZE:
                    pieces = [rnd.choice(pieces)]
                for p in pieces:
                    p["split"] = split
                if src in ONE_SIZE and split == "train":
                    continue  # chosen below, once the share is known
                (train if split == "train" else val).extend(pieces)
                if src not in ONE_SIZE and split == "train":
                    fixed += len(pieces)
        if src in ONE_SIZE:
            things_train_urls = tr

    # THINGS: as many drawings as bring the converted share to --sketch-share
    want = round(n_hand * args.sketch_share / (1 - args.sketch_share)) - fixed
    by = drawings["things_dataset_v2"]
    by_cat = collections.defaultdict(list)
    for u in sorted(things_train_urls):
        by_cat[by[u][0]["category"]].append(u)
    for us in by_cat.values():
        rnd.shuffle(us)
    order, cats = [], sorted(by_cat)
    while len(order) < len(things_train_urls):
        for c in cats:
            if by_cat[c]:
                order.append(by_cat[c].pop())
    chosen = order[:max(0, want)]
    for u in chosen:
        train.append(next(p for p in by[u] if p.get("split") == "train"))

    hand_val = read(hand / "v2c_all" / "val.jsonl")
    write(out / "mix" / "train.jsonl", hand_train + train)
    write(out / "mix" / "val.jsonl", hand_val)
    write(out / "mix" / "val_sketch.jsonl", val)

    # caption once per drawing: the original size, or the first size kept
    siblings, todo = {}, []
    by_url = collections.defaultdict(list)
    for p in train + val:
        by_url[(p["dataset"], p["url"])].append(p)
    for (src, u), ps in by_url.items():
        rep = min(drawings[src][u], key=lambda r: VARIANTS.index(r["variant"]))
        siblings[rep["key"]] = sorted({p["key"] for p in ps})
        todo.append(dict(rep, split=ps[0]["split"]))
    write(out / "caption_input" / "train.jsonl", [t for t in todo if t["split"] == "train"])
    write(out / "caption_input" / "val.jsonl", [t for t in todo if t["split"] == "val"])
    write(out / "todo_keys.jsonl", [dict(key=t["key"]) for t in todo])
    (out / "siblings.json").write_text(json.dumps(siblings))

    n_sk = len(train)
    print(f"hand-drawn train (fits 64x32): {n_hand}")
    print(f"converted train: {n_sk} ({n_sk / (n_hand + n_sk):.1%} of {n_hand + n_sk}); "
          f"THINGS drawings kept {len(chosen)} of {len(things_train_urls)} "
          f"({len({by[u][0]['category'] for u in chosen})} of {len(by_cat)} categories)")
    per = collections.Counter(p["source"] for p in train)
    print("  by source:", dict(per))
    print(f"converted val: {len(val)} pieces; drawings to caption: {len(todo)}")


def merge(args):
    out = Path(args.out)
    rows = {r["key"]: r for r in read(args.captions)}
    n0 = len(rows)
    siblings = json.loads((out / "siblings.json").read_text())
    stats = collections.Counter()
    for r in read(args.new):
        if r.get("failed") or r.get("unclear"):
            stats["unclear/failed"] += 1
            continue
        for k in siblings.get(r["key"], []):
            row = dict(r, key=k, captioned_as=r["key"], style="sketch")
            for lvl in ("short", "medium", "long"):
                row[lvl] = f"{args.tag}{r[lvl]}"
            row.pop("reasoning", None)
            rows[k] = row
            stats["pieces"] += 1
        stats["drawings"] += 1
    write(out / "captions_mix.jsonl", rows.values())
    print(f"captions_mix.jsonl: {len(rows)} rows ({len(rows) - n0} sketch pieces); {dict(stats)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--hand", required=True)
    p.add_argument("--sketch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sketch-share", type=float, default=0.32)
    p.add_argument("--val-frac", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--captions", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--new", required=True)
    m.add_argument("--tag", default="sketch: ")
    args = ap.parse_args()
    {"prep": prep, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
