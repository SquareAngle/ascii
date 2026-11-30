"""Guidance ablation for a text-conditioned run: sample the same prompts at several
classifier-free guidance strengths, with the same random seed at every strength, so the
only thing that changes between columns is the guidance.

    modal run modal_guidance.py --run cond_small_v1
    modal run modal_guidance.py --run cond_small_v1 --guidance "0,1,2,5,10" --remask low_confidence
    modal volume get ascii runs/<run>/guidance_<remask>_t<temp>.json ./

Writes runs/<run>/guidance_<remask>_t<temp>.json on the volume (and a local copy plus an
HTML page with one row per prompt, one column per guidance): every sample, and per-guidance
stats over all samples: ink (fraction of canvas cells that are not blank) and distinct
characters per sample.
"""
import html
import json
import os
from pathlib import Path

import modal

app = modal.App("artscii-guidance")
VOLUME = os.environ.get("ARTSCII_VOLUME", "ascii")
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "numpy", "pyyaml", "transformers==4.57.1", "sentencepiece")
    .env({"HF_HOME": "/hf"})
    .add_local_python_source("artscii")
)

PROMPTS = ["a cat", "a sitting dog", "a sailboat on the water", "a house with a chimney",
           "a rose", "a fish", "a car", "an owl perched on a branch", "a dragon",
           "a coffee cup", "a castle", "a skull"]


@app.function(image=image, gpu="A10G", volumes={"/vol": vol, "/hf": hf_vol}, timeout=3600,
              memory=32768)
def sweep(run: str, guidances: list[float], prompts: list[str], n: int, steps: int,
          remask: str, temperature: float, seed: int):
    import torch

    from artscii.data.dataset import PAD, render
    from artscii.diffusion.llada import sample
    from artscii.model.text import TextEncoder
    from artscii.sample import load_model

    vol.reload()
    run_dir = Path("/vol/runs") / run
    model, cfg = load_model(run_dir)
    H, W = cfg["canvas_h"], cfg["canvas_w"]
    encoder = TextEncoder(cfg["text_encoder"], cfg["text_max_len"]).to("cuda")
    texts = [p for p in prompts for _ in range(n)]
    with torch.no_grad():
        cond = encoder(texts)

    results = {"run": run, "remask": remask, "temperature": temperature, "steps": steps,
               "seed": seed, "prompts": prompts, "n": n, "by_guidance": []}
    for g in guidances:
        torch.manual_seed(seed)  # same noise for every guidance value
        x = sample(model, len(texts), H * W, steps, remask, temperature, cond=cond,
                   guidance=g)
        blank = (x == 0) | (x == PAD)
        ink = (~blank).float().mean(1)
        distinct = torch.tensor([len(set(row.tolist()) - {0, PAD}) for row in x])
        grids = [render(row, H, W) for row in x]
        results["by_guidance"].append(dict(
            guidance=g, ink=ink.mean().item(), distinct=distinct.float().mean().item(),
            samples=[dict(prompt=t, art=a, ink=i.item()) for t, a, i in zip(texts, grids, ink)]))
        print(f"guidance {g:>5}: ink {ink.mean():.3f}  distinct {distinct.float().mean():.1f}", flush=True)
    out = run_dir / f"guidance_{remask}_t{temperature}.json"
    out.write_text(json.dumps(results))
    vol.commit()
    return results


def write_page(res, path):
    gs = [b["guidance"] for b in res["by_guidance"]]
    head = "".join(f"<th>g = {g:g}<br><small>ink {b['ink']:.2f} · chars {b['distinct']:.0f}</small></th>"
                   for g, b in zip(gs, res["by_guidance"]))
    rows = []
    for i, prompt in enumerate(res["prompts"]):
        cells = []
        for b in res["by_guidance"]:
            arts = b["samples"][i * res["n"]:(i + 1) * res["n"]]
            cells.append("<td>" + "".join(f"<pre>{html.escape(s['art'].rstrip())}</pre>"
                                          for s in arts) + "</td>")
        rows.append(f"<tr><th class=p>{html.escape(prompt)}</th>{''.join(cells)}</tr>")
    path.write_text(f"""<!doctype html><meta charset=utf-8>
<title>Guidance ablation</title>
<style>
:root{{--bg:#fff;--fg:#1b1b1b;--muted:#666;--line:#ddd;--card:#f6f6f4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#e8e8e8;--muted:#999;--line:#333;--card:#1e1e1e}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:16px}}
table{{border-collapse:collapse}} th,td{{border:1px solid var(--line);vertical-align:top;padding:6px}}
thead th{{position:sticky;top:0;background:var(--bg);font-weight:600}}
small{{color:var(--muted);font-weight:400}} th.p{{text-align:left;max-width:9em}}
pre{{font:6.5px/1.0 ui-monospace,Menlo,monospace;background:var(--card);margin:0 0 4px;padding:3px}}
</style>
<h1>Guidance ablation: {html.escape(res['run'])}</h1>
<p>Sampler: {res['remask']} remasking, temperature {res['temperature']}, {res['steps']} steps,
seed {res['seed']} for every column. {res['n']} samples per prompt. ink = fraction of canvas
cells that are not blank; chars = distinct characters per sample.</p>
<table><thead><tr><th>prompt</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>
""")


@app.local_entrypoint()
def main(run: str, guidance: str = "0,1,2,3,5,8,12,20,50", prompts: str = "", n: int = 3,
         steps: int = 128, remask: str = "random", temperature: float = 0.7, seed: int = 0,
         out_dir: str = "."):
    gs = [float(g) for g in guidance.split(",")]
    ps = [p.strip() for p in prompts.split(";") if p.strip()] or PROMPTS
    res = sweep.remote(run, gs, ps, n, steps, remask, temperature, seed)
    stem = f"{out_dir}/guidance_{run}_{remask}_t{temperature}"  # not with_suffix: "t0.7"
    Path(f"{stem}.json").write_text(json.dumps(res))
    write_page(res, Path(f"{stem}.html"))
    print(f"{stem}.html")
