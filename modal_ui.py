"""Web UI for the text-conditioned models: pick a model, type a prompt, and watch the
piece fill in step by step.

    modal serve modal_ui.py     # temporary URL, reloads on edits, stops with Ctrl-C
    modal deploy modal_ui.py    # stable URL, scales to zero when idle
    modal run modal_ui.py --prompt "a horse"   # no web endpoint: sample every model

The page (ui/index.html) and its API are served by one GPU container that loads all
checkpoints in MODELS and the shared FLAN-T5 encoder once, at startup (the first request
after an idle period waits for this, roughly a minute). The API samples the whole
piece in one go and returns the final grid plus the step at which each cell was
committed; the page replays those steps, so what you watch is the model's real
unmasking order, slowed down to a visible pace.

    GET  /api/models     the models the page can choose from
    POST /api/generate   {"model", "prompt", "guidance"?, "steps"?, "seed"?}

The deployed URL is public. To require a shared passcode, create a Modal secret before
deploying (the page then asks for it once and remembers it in the browser):
    modal secret create artscii-ui ARTSCII_UI_PASSWORD=<passcode>
    modal deploy modal_ui.py
At most one GPU container runs (max_containers=1), and it scales to zero after SCALEDOWN
seconds without requests, so it costs nothing while unused. Stop it with
`modal app stop artscii-ui`.
"""
import os
from pathlib import Path

import modal

app = modal.App("artscii-ui")
VOLUME = os.environ.get("ARTSCII_VOLUME", "ascii")
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "numpy", "pyyaml", "transformers==4.57.1", "sentencepiece",
                 "fastapi[standard]==0.115.12")
    .env({"HF_HOME": "/hf"})
    .add_local_python_source("artscii")
    .add_local_file(Path(__file__).parent / "ui" / "index.html", "/root/ui/index.html")
)

# id shown to the page -> run name on the volume, the group it is listed under (the data
# it was trained on), a label and a one-line note. The page lists models in this order.
MODELS = {
    "mix-large-decay-good": dict(run="mix_large_decay_good", group="mix", label="large · good decay",
                                 note="118.1M parameters. 80k steps on the mix (cropped art + "
                                      "sketches), then a 10k-step decay on the good pieces. the "
                                      "best on good art (val loss 0.142), and the default."),
    "mix-large-decay-mix": dict(run="mix_large_decay_mix", group="mix", label="large · mix decay",
                                note="118.1M parameters. 80k steps on the mix, then a 10k-step "
                                     "decay on the mix. the best all-rounder, sketches included."),
    "mix-large-no-decay": dict(run="mix_large_pre80k", group="mix", label="large · no decay",
                               note="118.1M parameters. 80k steps on the mix at a flat learning "
                                    "rate, before any decay."),
    "mix-base-decay-good": dict(run="mix_base_decay_good", group="mix", label="base · good decay",
                                note="56.3M parameters. 50k steps on the mix, then a 10k-step "
                                     "decay on the good pieces."),
    "mix-base-decay-mix": dict(run="mix_base_decay_mix", group="mix", label="base · mix decay",
                               note="56.3M parameters. 50k steps on the mix, then a 10k-step "
                                    "decay on the mix."),
    "mix-base-no-decay": dict(run="mix_base_pre50k", group="mix", label="base · no decay",
                              note="56.3M parameters. 50k steps on the mix at a flat learning "
                                   "rate, before any decay."),
    "v2-decay-good": dict(run="v2_base_decay_good", group="v2", label="base · good decay",
                          note="56.3M parameters. 50k steps on all v2 data, then a 10k-step "
                               "decay on the good pieces. the best of the human-drawn-only "
                               "models on good art."),
    "v2-decay-all": dict(run="v2_base_decay_all", group="v2", label="base · all decay",
                         note="56.3M parameters. 50k steps on all v2 data, then a 10k-step "
                              "decay on all of it (the control)."),
    "v2-good-only": dict(run="v2_base_B60k", group="v2", label="base · good only",
                         note="56.3M parameters. 60k steps on the good v2 pieces only."),
    "v2-no-decay": dict(run="v2_base_pre50k", group="v2", label="base · no decay",
                        note="56.3M parameters. 50k steps on all v2 data at a flat learning "
                             "rate, before any decay."),
    "small-30k": dict(run="cond_small_v1", group="v1", label="small · 30k steps",
                      note="22.9M parameters, original data. the first run."),
    "small-60k": dict(run="cond_small_60k", group="v1", label="small · 60k steps",
                      note="22.9M parameters, original data, trained twice as long."),
    "base-30k": dict(run="cond_base_30k", group="v1", label="base · 30k steps",
                     note="56.3M parameters, original data."),
}
DEFAULT_MODEL = "mix-large-decay-good"
UI_SECRET = os.environ.get("ARTSCII_UI_SECRET", "artscii-ui")  # holds ARTSCII_UI_PASSWORD


def _ui_secrets():
    """The passcode secret if it exists (then the page asks for it), else none (open)."""
    secret = modal.Secret.from_name(UI_SECRET)
    try:
        secret.hydrate()
    except modal.exception.NotFoundError:
        return []
    return [secret]
SCALEDOWN = 300  # seconds without requests before the container stops


@app.cls(image=image, gpu="A10G", volumes={"/vol": vol, "/hf": hf_vol}, memory=32768,
         secrets=_ui_secrets(),
         scaledown_window=SCALEDOWN, max_containers=1, timeout=600)
@modal.concurrent(max_inputs=4)
class Server:
    @modal.enter()
    def load(self):
        import threading

        from artscii.model.text import TextEncoder
        from artscii.sample import load_model

        self.models, self.cfgs = {}, {}
        for key, m in MODELS.items():
            self.models[key], self.cfgs[key] = load_model(f"/vol/runs/{m['run']}")
        enc_names = {c["text_encoder"] for c in self.cfgs.values()}
        assert len(enc_names) == 1, f"models use different text encoders: {enc_names}"
        c = next(iter(self.cfgs.values()))
        self.encoder = TextEncoder(c["text_encoder"], c["text_max_len"]).to("cuda")
        self.lock = threading.Lock()  # one sample at a time on the GPU

    @modal.method()
    def generate(self, model: str, prompt: str, guidance: float = 5.0, steps: int = 128,
                 seed: int = 0):
        """The API's sampling, also callable privately: modal run modal_ui.py --prompt ..."""
        return self._generate(model, prompt, guidance, steps, seed)

    def _generate(self, model: str, prompt: str, guidance: float, steps: int, seed: int):
        import time

        import torch

        from artscii.data.dataset import CHARS, MASK, PAD
        from artscii.diffusion.llada import sample

        net, cfg = self.models[model], self.cfgs[model]
        H, W = cfg["canvas_h"], cfg["canvas_w"]
        t0 = time.time()
        with self.lock, torch.no_grad():
            cond = self.encoder([prompt])
            torch.manual_seed(seed)
            _, traj = sample(net, 1, H * W, steps, "random", 0.7, cond=cond,
                             guidance=guidance, return_trajectory=True)
        hist = torch.stack(traj)[:, 0]  # [steps, H*W]
        done = hist != MASK
        # step (1-based) at which each cell was committed; committed cells never change
        step = torch.where(done.any(0), done.float().argmax(0) + 1, 0).tolist()
        final = hist[-1].tolist()
        text = "".join(" " if t in (PAD, MASK) else CHARS[t] for t in final)
        return dict(text=text, step=step, W=W, H=H, steps=steps, seed=seed,
                    seconds=round(time.time() - t0, 2))

    @modal.asgi_app()
    def web(self):
        import random

        import hmac

        from fastapi import FastAPI, Header, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field

        api = FastAPI(title="artscii")
        page = Path("/root/ui/index.html").read_text()

        class Request(BaseModel):
            model: str = DEFAULT_MODEL
            prompt: str = Field(min_length=1, max_length=200)
            guidance: float = Field(5.0, ge=0, le=20)
            steps: int = Field(128, ge=16, le=512)
            seed: int | None = Field(None, ge=0, le=2**32 - 1)  # None: a random seed

        @api.get("/", response_class=HTMLResponse)
        def index():
            return page

        password = os.environ.get("ARTSCII_UI_PASSWORD", "")

        @api.get("/api/models")
        def models():
            return dict(default=DEFAULT_MODEL, passcode=bool(password),
                        models=[dict(id=k, group=m["group"], label=m["label"], note=m["note"])
                                for k, m in MODELS.items()])

        @api.post("/api/generate")
        def generate(req: Request, x_artscii_passcode: str = Header("")):
            if password and not hmac.compare_digest(x_artscii_passcode.encode(), password.encode()):
                raise HTTPException(401, "wrong or missing passcode")
            if req.model not in self.models:
                raise HTTPException(400, f"unknown model {req.model!r}")
            seed = req.seed if req.seed is not None else random.randrange(2**31)
            return self._generate(req.model, req.prompt.strip(), req.guidance, req.steps, seed)

        return api


@app.local_entrypoint()
def main(prompt: str = "a horse", model: str = "", guidance: float = 5.0, seed: int = 0,
         out: str = ""):
    """Sample without the web endpoint (nothing public): every model, or one, printed as
    text; --out also saves the responses as JSON."""
    import json

    keys = [model] if model else list(MODELS)
    server = Server()
    res = {k: server.generate.remote(k, prompt, guidance, 128, seed) for k in keys}
    for k, r in res.items():
        rows = [r["text"][i:i + r["W"]].rstrip() for i in range(0, len(r["text"]), r["W"])]
        print(f"--- {k} ({r['seconds']}s)\n" + "\n".join(rows).strip("\n"))
    if out:
        Path(out).write_text(json.dumps(res))
