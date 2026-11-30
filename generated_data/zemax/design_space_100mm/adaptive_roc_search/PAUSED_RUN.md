# Paused Adaptive ROC Search

Stopped on 2026-11-24 at the user's request. The detached runner and its dedicated OpticStudio trace process tree were terminated; the separate interactive OpticStudio window was left untouched.

## Checkpoint

- Refinement round 1: 157 result rows
- Refinement round 2: 115 result rows
- Validation plan: 80 candidates, 240 traces total
- Validation runs saved: 207 rows
- Last complete validation row: `nib_75mm`, length 1750 mm, load radius 400 mm, ROC 6750 mm, seed 50040, replicate 3
- The interrupted trace was last observed at `nib_75mm`, length 1750 mm, load radius 400 mm, ROC 6000 mm, seed 50000. It was not present in the saved validation CSV and should be rerun.

The runner skips completed `(geometry, ROC, seed)` rows when resumed, so the existing CSVs are the durable checkpoint.

## Resume

Because both refinement rounds are already complete, resume validation directly with:

```bash
/home/gabrielblackett/gaussian-env/bin/python /home/gabrielblackett/dummy_load/zemax/adaptive_roc_search.py --stage validate
```

This resumes from the default output directory, skips completed validation seeds, finishes the remaining traces, and writes the validation summaries and score-curve plots. Do not use `--stage all` here: it can generate additional refinement proposals from the already-refined metrics.
