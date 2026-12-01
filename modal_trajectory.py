"""Watch pieces being drawn: sample a few prompts and record the grid after every step,
then write a self-contained HTML player (play/pause, a step slider, speed) with one panel
per prompt and remask rule, all stepping together.

    modal run modal_trajectory.py --run cond_small_60k
    modal run modal_trajectory.py --run cond_base_30k --prompts "a horse;a lighthouse" \\
        --remask random,low_confidence --guidance 5

Each remask rule samples with the same seed, so random vs low_confidence panels start from
the same noise. Cells still masked show as a shaded block; the cells committed at the
current step are highlighted. Writes trajectory_<run>.json and trajectory_<run>.html
into --out-dir (nothing is written to the volume).
"""
import html
import json
import os

import modal

app = modal.App("artscii-trajectory")
VOLUME = os.environ.get("ARTSCII_VOLUME", "ascii")
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "numpy", "pyyaml", "transformers==4.57.1", "sentencepiece")
    .env({"HF_HOME": "/hf"})
    .add_local_python_source("artscii")
)

PROMPTS = ["a horse", "an elephant", "a butterfly", "a lighthouse", "a penguin", "a bicycle"]


@app.function(image=image, gpu="A10G", volumes={"/vol": vol, "/hf": hf_vol}, timeout=3600,
              memory=32768)
def record(run: str, prompts: list[str], remasks: list[str], guidance: float, steps: int,
           temperature: float, seed: int):
    """Per remask rule and prompt: the final grid and the step at which each cell was
    committed. A committed cell never changes, so these two lists rebuild every frame,
    and the result stays small (a full frame list is too large to return)."""
    import torch

    from artscii.diffusion.llada import sample
    from artscii.model.text import TextEncoder
    from artscii.sample import load_model

    vol.reload()
    model, cfg = load_model(f"/vol/runs/{run}")
    H, W = cfg["canvas_h"], cfg["canvas_w"]
    encoder = TextEncoder(cfg["text_encoder"], cfg["text_max_len"]).to("cuda")
    with torch.no_grad():
        cond = encoder(prompts)
    out = {"run": run, "H": H, "W": W, "prompts": prompts, "guidance": guidance,
           "steps": steps, "temperature": temperature, "seed": seed, "frames": {}}
    for remask in remasks:
        torch.manual_seed(seed)
        _, traj = sample(model, len(prompts), H * W, steps, remask, temperature, cond=cond,
                         guidance=guidance, return_trajectory=True)
        from artscii.data.dataset import MASK

        hist = torch.stack(traj)  # [steps, n, H*W]
        # first step at which a cell is not MASK (1-based); 0 = never committed
        done = hist != MASK
        first = torch.where(done.any(0), done.float().argmax(0) + 1, torch.zeros_like(done[0], dtype=torch.long))
        out["frames"][remask] = [dict(final=hist[-1, i].tolist(), step=first[i].tolist())
                                 for i in range(len(prompts))]
    return out


def write_player(res, path):
    H, W = res["H"], res["W"]
    from artscii.data.dataset import CHARS, PAD

    panels = []  # one per (prompt, remask): the final grid as text + each cell's commit step
    for remask, per_prompt in res["frames"].items():
        for prompt, rec in zip(res["prompts"], per_prompt):
            text = "".join(" " if t == PAD else CHARS[t] for t in rec["final"])
            panels.append(dict(prompt=prompt, remask=remask, text=text, step=rec["step"]))
    data = json.dumps(dict(steps=res["steps"], W=W, panels=panels))
    title = f"Drawing over time: {res['run']}"
    path.write_text(f"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#fff;--fg:#1b1b1b;--muted:#666;--line:#ddd;--card:#f6f6f4;--mask:#c9c9c4;--new:#1f6feb}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#e8e8e8;--muted:#999;--line:#333;--card:#1e1e1e;--mask:#444;--new:#58a6ff}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:16px}}
.bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap;border-bottom:1px solid var(--line)}}
input[type=range]{{flex:1;min-width:160px}} button,select{{font:inherit;padding:4px 10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;margin-top:12px}}
.panel{{border:1px solid var(--line);border-radius:8px;padding:8px}} .panel h3{{margin:0 0 6px;font-size:13px}}
.panel h3 small{{color:var(--muted);font-weight:400}}
pre{{font:7.5px/1.0 ui-monospace,Menlo,monospace;background:var(--card);margin:0;padding:4px;overflow:hidden}}
.m{{color:var(--mask)}} .n{{color:var(--new);font-weight:700}} .muted{{color:var(--muted)}}
</style>
<h1>{html.escape(title)}</h1>
<p class=muted>Guidance {res['guidance']}, temperature {res['temperature']}, {res['steps']} steps, seed {res['seed']} for every panel.
Shaded blocks are still masked; blue characters were committed at the current step.</p>
<div class=bar><button id=play>Play</button><input id=step type=range min=1 max={res['steps']} value=1>
<span id=label>step 1 / {res['steps']}</span><label>speed <select id=speed><option value=120>slow</option>
<option value=50 selected>normal</option><option value=15>fast</option></select></label></div>
<div class=grid id=grid></div>
<script>
const D = {data};
const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;');
const grid = document.getElementById('grid'), slider = document.getElementById('step'),
      label = document.getElementById('label'), play = document.getElementById('play'),
      speed = document.getElementById('speed');
const pres = D.panels.map(p => {{
  const el = document.createElement('div'); el.className = 'panel';
  el.innerHTML = `<h3>${{esc(p.prompt)}} <small>${{p.remask}}</small></h3><pre></pre>`;
  grid.appendChild(el); return el.querySelector('pre');
}});
function show(s) {{
  D.panels.forEach((p, i) => {{
    let out = '', run = '', cls = '';
    const flush = () => {{ if (run) out += cls ? `<span class=${{cls}}>${{esc(run)}}</span>` : esc(run); run = ''; }};
    for (let k = 0; k < p.text.length; k++) {{
      if (k > 0 && k % D.W === 0) {{ flush(); cls = ''; out += '\\n'; }}
      const c0 = p.step.at(k), hidden = c0 === 0 || c0 > s;
      const ch = hidden ? '\\u2592' : p.text.charAt(k), c = hidden ? 'm' : (c0 === s ? 'n' : '');
      if (c !== cls) {{ flush(); cls = c; }}
      run += ch;
    }}
    flush(); pres[i].innerHTML = out;
  }});
  label.textContent = `step ${{s}} / ${{D.steps}}`;
}}
let timer = null;
function tick() {{
  let s = +slider.value; if (s >= D.steps) {{ stop(); return; }}
  slider.value = s + 1; show(s + 1); timer = setTimeout(tick, +speed.value);
}}
function stop() {{ clearTimeout(timer); timer = null; play.textContent = 'Play'; }}
play.onclick = () => {{
  if (timer) {{ stop(); return; }}
  if (+slider.value >= D.steps) slider.value = 1;
  play.textContent = 'Pause'; tick();
}};
slider.oninput = () => {{ stop(); show(+slider.value); }};
show(1);
</script>""")


@app.local_entrypoint()
def main(run: str, prompts: str = "", remask: str = "random,low_confidence",
         guidance: float = 5.0, steps: int = 128, temperature: float = 0.7, seed: int = 0,
         out_dir: str = "."):
    from pathlib import Path

    ps = [p.strip() for p in prompts.split(";") if p.strip()] or PROMPTS
    rs = [r.strip() for r in remask.split(",") if r.strip()]
    res = record.remote(run, ps, rs, guidance, steps, temperature, seed)
    stem = f"{out_dir}/trajectory_{run}"
    Path(f"{stem}.json").write_text(json.dumps(res))
    write_player(res, Path(f"{stem}.html"))
    print(f"{stem}.html")
