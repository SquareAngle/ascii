# Status: data-quality heuristics

- [x] Branch stripped to data code (training lives on `tanmayi-dev`)
- [x] `clean.py --dump_rejected` (train/val outputs unchanged, checked by sha1)
- [x] `artscii/data/quality.py`: 47 per-piece metrics (+3 model-NLL metrics from a GPU run)
- [x] `artscii/data/quality_analyze.py`: redundancy, per-metric AUC, forward selection, L1, tree
- [x] `artscii/data/quality_viewer.py`: Quality Lab page (ranges + shared good/bad labels)
      https://claude.ai/artifact/TG4LqTbr9BajWtT9Ti4vU3
- [ ] Human labels in the Quality Lab, then re-run the analysis on them
- [ ] Turn the chosen ranges into a keep-filter

```bash
python -m artscii.data.clean --dump_rejected   # -> processed/rejected.jsonl
python -m artscii.data.quality                 # -> ~/artscii_data/quality/{pieces,metrics}.jsonl
python -m artscii.data.quality_analyze --labels <labels.jsonl ...>
python -m artscii.data.quality_viewer          # -> ~/artscii_data/quality/viewer.html
```
