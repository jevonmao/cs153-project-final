# Data

This project deliberately ships only **small, safe, regenerable** data. The
large artifacts (multi-GB solver outputs, training datasets, model weights)
live on the Hugging Face Hub and are **not** committed here — see the pointers
below.

## What IS in the repo

| Path | Size | What it is |
|------|------|-----------|
| `gto_lookup/data/hu_200bb_ranges.txt` | 148 KB | Solver-exported HU 200BB preflop ranges (5 spots) used by the preflop GTO tool. |
| `solver/data/canonical_flops.txt`, `canonical_flops_stratified.txt` | ~40 KB | Strategically-stratified canonical flop sets used to drive batch solves. |
| `solver/data/hu_200bb_ranges.txt` | 148 KB | The Rust solver's copy of the same preflop ranges. |
| `eval/results/*.jsonl` + `summary.json` | ~14 MB | **Evaluation evidence:** per-decision model predictions vs solver-gold for every benchmarked model. Lets anyone re-score the headline numbers offline. |
| `examples/example_predictions.jsonl` | <1 KB | Four illustrative prediction records. |

## What is NOT in the repo (and where to get it)

| Artifact | Why excluded | Where it lives |
|----------|--------------|----------------|
| Training / validation / test splits (`researcher-api-client/src/data/training_vN/`) | Hundreds of MB; regenerable | HF Hub dataset (private during the course) — regenerate with `researcher-api-client/scripts/prepare_training_data.py` from a collected `gtow_examples_vN.jsonl`. |
| Pre-solved postflop combo database | ~115 GB of `.solve` files | Regenerable with `solver/scripts/` + the Rust solver. Point `SOLVES_COMBO_ROOT` at a local copy to use `gto_lookup.GtoLookup`. |
| Fine-tuned model weights | ~16 GB merged checkpoint | HF Hub: `jevonmao/llama31-8b-gtow-lora` (and `…-v4-postflop`). |

## Regenerating the training data (sketch)

1. Collect labelled decisions vs GTO Wizard:
   `researcher-api-client/src/collect_data.py --num-hands 50000`
2. Merge collections: `researcher-api-client/scripts/merge_gtow_examples.py`
3. Split into ShareGPT JSONL (by `hand_id`, no leakage):
   `researcher-api-client/scripts/prepare_training_data.py`

See `docs/TRAINING_PIPELINE.md` and `docs/DEV_GUIDE.md` for the full pipeline.
