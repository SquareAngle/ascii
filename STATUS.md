# Status: data-quality heuristics

- [x] Branch stripped to data code (training lives on `tanmayi-dev`)
- [x] `clean.py --dump_rejected` (train/val outputs unchanged, checked by sha1)
- [x] `artscii/data/quality.py`: 66 per-piece metrics in 7 groups (+3 model-NLL metrics from a GPU run)
- [x] `artscii/data/quality_analyze.py`: redundancy (Spearman + mutual information), per-metric
      AUC, forward selection (all and content-only), L1, tree
- [x] `artscii/data/quality_viewer.py`: Quality Lab page (ranges + shared good/bad labels)
      https://claude.ai/artifact/TG4LqTbr9BajWtT9Ti4vU3
- [x] Image-based labels (rendered contact sheets, `render_sheets.py`): 2,040 pieces
- [x] `artscii/data/quality_score.py`: P(good) for every kept piece, nothing dropped
- [x] New sources: chris.com + Joan Stark (Wayback), THE.ASCII.ART.EMPORIUM site mirrors (HF)
- [x] Artist signatures (`jgs`, `ejm97`, `-Row`, ...) stripped in `clean.py` before filtering
      (`artscii/data/signatures.{py,txt}`; list curated from edge-placed tokens)
- [x] Threshold: P(good) >= 0.5 (Sahir, 2026-12-01)
- [x] Quality model now 12 metrics, fit on signature-stripped labels (CV AUC 0.856):
      22,679 of 103,094 pass. Page: `artscii/data/score_viewer.py`
      https://claude.ai/artifact/KiPhBTVaBuByusGYz5HeqG
- [x] Page: per-piece "Why?" (each metric's push in log-odds) and shared Mark good/bad
      overrides (db collection `overrides`); fold them in with `artscii/data/overrides.py`
      then re-run quality_score + score_viewer. Added `dwb` to signatures.txt.
- [x] Overrides removed from the page again (it's shared as a standalone HTML file).
- [x] `clean.py` splits collages (`split_blank.py`): cuts at 2+ blank rows or 2+ blank
      columns, merging parts too small to stand alone (captions) back in. 1 blank row was
      tried and rejected: it cut 11% of labelled-good drawings (lions, skeletons, maps).
      processed_v2: 110,366 kept (35,468 pieces split), 25,603 pass (was 22,676).
- [x] `clean.py` strips captions (`captions.py`) after splitting: text rows at the top/bottom
      edge (titles, credits, comments) separated by a blank row, or prose touching the
      drawing; rows with more than 3 drawing characters are kept. The scorer applies the same
      cleaning to labelled pieces. processed_v2: 101,526 kept (21,879 lost a caption; 9.7k more
      duplicates, since the same drawing posted with different text now collapses), 22,993 pass.

```bash
python -m artscii.scrape.wayback_chris         # -> raw/chris_com.jsonl (Wayback, 1.5 s/page)
python -m artscii.scrape.emporium              # -> raw/emporium.jsonl (needs the HF tarball)
python -m artscii.data.clean --out processed_v2 --dump_rejected
python -m artscii.data.quality                 # -> ~/artscii_data/quality/{pieces,metrics}.jsonl
python -m artscii.data.quality_analyze --labels <labels.jsonl ...>
python -m artscii.data.quality_score           # -> processed_v2/quality.jsonl {key, p_good, pass}
python -m artscii.data.quality_viewer          # -> ~/artscii_data/quality/viewer.html
python -m artscii.data.score_viewer            # -> ~/artscii_data/quality/score_viewer.html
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

## Signatures (2026-12-01)

`clean.py` now removes artist signatures before the filters and dedup: known initials or
names from `signatures.txt` standing alone (optionally with "-", "by", a year), dash-signed
names ending a row, and asciiworld footers. Rows holding only a signature are dropped and
the piece is re-trimmed; the removed text is kept in the record's `signature` field.
Letters that are usually part of drawings (bb, dd, db, aa, JL, LS) are not on the list.
processed_v2 rebuilt: 27,707 kept pieces had a signature removed; kept 104,481 -> 103,094
(signed and unsigned copies of the same drawing now dedup); 21,801 pass at 0.5.
Pre-signature stats/scores: `~/artscii_data/processed_v2_presig/`.

## Result (processed_v2, before signature stripping)

104,481 kept pieces (78,781 before; +3,949 chris_com, +21,751 emporium). 21,892 pass
P(good) >= 0.5: asciiart_eu 50%, chris_com 44%, ascii_art_de 37%, ascii_co_uk 22%,
emporium 19%, Usenet 17%. On held-out random labels the model scores AUC 0.86-0.88; at 0.5
about 66-74% of passing pieces are good and it keeps about two thirds of the good ones.
