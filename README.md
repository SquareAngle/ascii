# ascii: data pipeline (sahir-dev)

This branch holds only the **data side** of the project: scraping, cleaning, and
quality heuristics for hand-drawn ASCII art. Model training (text conditioning,
Modal launchers) lives on `tanmayi-dev`.

> Do not merge this branch into `tanmayi-dev` or `main` as is: it deletes the training
> code. Cherry-pick the data commits instead.

```bash
bash scripts/setup_env.sh                       # uv venv in .venv
python -m artscii.scrape.asciiart_eu [--usenet] # also ascii_co_uk, ascii_art_de
python -m artscii.data.clean                    # -> ~/artscii_data/processed/
```
