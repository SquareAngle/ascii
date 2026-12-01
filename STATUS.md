# Status: data-quality heuristics

- [x] Branch stripped to data code (training lives on `tanmayi-dev`)
- [x] `clean.py --dump_rejected` (train/val outputs unchanged, checked by sha1)
- [x] `artscii/data/quality.py`: 66 per-piece metrics in 7 groups (+3 model-NLL metrics from a GPU run)
- [x] `artscii/data/quality_analyze.py`: redundancy (Spearman + mutual information), per-metric
      AUC, forward selection (all and content-only), L1, tree
- [x] `artscii/data/quality_viewer.py`: Quality Lab page (ranges + shared good/bad labels)
      https://claude.ai/artifact/TG4LqTbr9BajWtT9Ti4vU3
- [x] Image-based labels (rendered contact sheets, `render_sheets.py`): 1,800 pieces
- [x] `artscii/data/quality_score.py`: P(good) for every kept piece, nothing dropped
- [x] New sources: chris.com + Joan Stark (Wayback), THE.ASCII.ART.EMPORIUM site mirrors (HF)
- [ ] Sahir: decide the P(good) threshold / which ranges to keep, then filter training data

```bash
python -m artscii.scrape.wayback_chris         # -> raw/chris_com.jsonl (Wayback, 1.5 s/page)
python -m artscii.scrape.emporium              # -> raw/emporium.jsonl (needs the HF tarball)
python -m artscii.data.clean --out processed_v2 --dump_rejected
python -m artscii.data.quality                 # -> ~/artscii_data/quality/{pieces,metrics}.jsonl
python -m artscii.data.quality_analyze --labels <labels.jsonl ...>
python -m artscii.data.quality_score           # -> processed_v2/quality.jsonl {key, p_good, pass}
python -m artscii.data.quality_viewer          # -> ~/artscii_data/quality/viewer.html
python -m artscii.data.render_sheets SAMPLE.jsonl OUT_DIR   # PNG sheets for labelling by eye
```

## Decisions made overnight (2026-11-30), all reversible

- **Sources.** textart.io skipped: its tag pages return HTTP 500 to our (honest) user agent.
  Emporium: only `mirrors/` (site collections with topic folders as categories); Usenet
  and `textfiles/` folders skipped (no category labels), `asciipr0n` skipped (NSFW),
  date-named comic strips (asciiartfarts, nerdboy, ...) skipped (no real category).
- **Same pipeline.** New sources go through `clean.py` unchanged (same filters, dedup, hash
  split), listed after the old sources so existing pieces win duplicates. `strip_chatter`
  (drops Usenet headers/prose lines) also runs on chris_com and emporium text files.
  Output goes to `processed_v2/`; `processed/` is untouched (old train pieces verified
  identical inside processed_v2).
- **Quality filter marks, doesn't drop.** `quality.jsonl` lists every kept piece with
  P(good); `pass` = P(good) >= 0.5. The model: logistic regression on 7 non-redundant
  content metrics (`left_align_frac, largest_comp_frac, bigram_entropy, blank_frac,
  row_len_std, row_period, n_words`), no size/aspect metrics.
- **Rubric** (labels/RUBRIC.md): captioned drawings OK, tiny (<~5 rows) bad, text/banners,
  collages, image-conversion fills bad.
