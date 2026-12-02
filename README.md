# ascii art generation
Text-to-ASCII art generation using masked diffusion

## Training on Modal
`modal_train.py`, `modal_eval.py` and `modal_caption.py` run training, evaluation and VLM captioning on Modal GPUs, with data and checkpoints kept on a Modal Volume named `ascii`. Setup and usage are in each file's docstring:

```bash
modal volume put ascii ~/artscii_data/processed /processed
python modal_train.py --overrides "name=uncond_small_modal"   # deploys, spawns, exits
modal run modal_eval.py --runs uncond_small_modal
modal volume get ascii runs/uncond_small_modal ./runs/
modal run modal_caption.py --limit 20   # caption pilot -> captions/pilot.html
```

## Text conditioning
Setting `captions` in the config (see `configs/cond_small.yaml`) trains a text-conditioned model:
- A frozen FLAN-T5-large encoder (`artscii/model/text.py`) embeds each piece's caption every step. Each time a piece is loaded, one of its short, medium or long captions is picked at random.
- Every transformer block cross-attends to the caption.
- 10% of captions, plus pieces without a usable caption, are replaced by a learned null condition. That is what makes classifier-free guidance possible at sampling time.

```bash
modal volume put ascii captions.jsonl /captions/captions.jsonl
python modal_train.py --config configs/cond_small.yaml
modal run modal_eval.py --runs cond_small --prompts "a cat;a sailboat on the water" --guidance 2
```

Tests: `python -m tests.test_cond`.

## Web UI
`modal_ui.py` serves a small page (`ui/index.html`) for trying the text-conditioned models: pick one of the three trained runs, type a prompt, and watch the piece fill in step by step. One GPU container loads all three checkpoints; the page replays the model's real commit order at a visible pace.

```bash
modal serve modal_ui.py    # temporary public URL while the command runs
modal deploy modal_ui.py   # stable public URL; scales to zero when idle
modal run modal_ui.py --prompt "a horse"   # no web endpoint: sample all three models in the terminal
```
