"""Underfitting check for a finished run: loss on random training pieces vs validation
pieces, both measured with validation settings (EMA weights, eval mode so no dropout, no
flip/shift augmentation, real captions with no caption dropout, and the fixed masking
seeds of artscii.train.evaluate). The training-loss curve can't answer this, because
dropout, augmentation and caption dropout all inflate it.

    modal run modal_fitcheck.py --run cond_small_v1
    modal run modal_fitcheck.py --run cond_base_30k --n 2000

Train loss about equal to val loss: the model isn't memorizing (underfitting: too small or
trained too briefly). Train loss clearly below val: it has started to memorize, so data or
regularization is the limit rather than size. Compare the difference with the spread
between val_n and val_full, which is sampling noise.

Writes runs/<run>/fitcheck.json on the volume. Conditional runs also report the loss with
the null condition (val_loss_uncond); unconditional runs report val_loss only.
"""
import json
import os

import modal

app = modal.App("artscii-fitcheck")
VOLUME = os.environ.get("ARTSCII_VOLUME", "ascii")
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "numpy", "pyyaml", "pillow", "transformers==4.57.1",
                 "sentencepiece")
    .env({"HF_HOME": "/hf"})
    .add_local_python_source("artscii")
)


@app.function(image=image, gpu="A10G", volumes={"/vol": vol, "/hf": hf_vol}, timeout=3600,
              memory=32768)
def check(run: str, n: int, seed: int):
    import torch
    from torch.utils.data import DataLoader, Subset

    from artscii.data.dataset import AsciiArtDataset, collate, load_captions
    from artscii.sample import load_model
    from artscii.train import evaluate

    vol.reload()
    run_dir = f"/vol/runs/{run}"
    model, cfg = load_model(run_dir)
    H, W = cfg["canvas_h"], cfg["canvas_w"]
    caps, enc = None, None
    if cfg.get("captions"):
        from artscii.model.text import TextEncoder
        caps = load_captions(cfg["captions"], cfg.get("min_confidence", 0.0))
        enc = TextEncoder(cfg["text_encoder"], cfg["text_max_len"]).to("cuda")
    sets = {s: AsciiArtDataset(f"{cfg['data_dir']}/{s}.jsonl", H, W, captions=caps)
            for s in ("train", "val")}  # flip_p/shift_p default to 0: no augmentation
    g = torch.Generator().manual_seed(seed)
    out = {"run": run, "step": torch.load(f"{run_dir}/ckpt.pt", map_location="cpu")["step"],
           "n": n, "seed": seed}
    for name, ds in [(f"train_{n}", sets["train"]), (f"val_{n}", sets["val"]),
                     ("val_full", sets["val"])]:
        if name != "val_full":
            ds = Subset(ds, torch.randperm(len(ds), generator=g)[:n].tolist())
        loader = DataLoader(ds, 256, collate_fn=collate, num_workers=4)
        out[name] = dict(evaluate(model, loader, "cuda", enc), pieces=len(ds))
        print(name, out[name], flush=True)
    with open(f"{run_dir}/fitcheck.json", "w") as fh:
        json.dump(out, fh, indent=1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(run: str, n: int = 1000, seed: int = 0):
    out = check.remote(run, n, seed)
    tr, va, full = out[f"train_{n}"], out[f"val_{n}"], out["val_full"]
    print(f"{run} @ step {out['step']}: train {tr['val_loss']:.4f}  val {va['val_loss']:.4f}  "
          f"val_full {full['val_loss']:.4f}  (train - val = {tr['val_loss'] - va['val_loss']:+.4f}; "
          f"noise scale |val - val_full| = {abs(va['val_loss'] - full['val_loss']):.4f})")
