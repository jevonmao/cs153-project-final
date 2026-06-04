# Architecture

A map of how the pieces fit together. See the README for the high-level diagram;
this file is the component-by-component reference.

## 1. Data engine — solver-true supervision

### Rust CFR solver (`solver/`)
An AGPL fork of `b-inary/postflop-solver`. Discounted-CFR postflop solver.

- `solver/src/` — the engine (action tree, range/equity, CFR iterations).
- `solver/examples/live_solver.rs` — a long-lived stdin/stdout solver process.
- `solver/solver_wrapper/` — Python bindings:
  - `LiveSolver` spawns `target/release/examples/live_solver`, sends
    `solve(matchup, board)`, then navigates the game tree via `query(...)`.
  - Returns `QueryResult` with per-action frequencies, range advantage, equity
    buckets; auto-snaps live bet sizes to the solved tree.
- `solver/scripts/` — batch dataset generation (canonical flop stratification,
  SFT/preference data, equity data, distillation prep).

### GTO Wizard client (`researcher-api-client/`)
Async client + data collection against the GTO Wizard Researcher API.

- `src/models.py` — Pydantic schemas mirroring the API.
- `src/prompt_formatter.py` — turns a `GameServiceResponse` into the natural-language
  hand narrative the model is trained on; parses model actions back to API calls.
- `src/collect_data.py` — plays hands and writes `gtow_examples.jsonl`
  (solver-labelled decisions), applying the pre-action state correction at write time.
- `scripts/` — `prepare_training_data.py` (ShareGPT split by `hand_id`),
  `merge_gtow_examples.py`, `push_hub_dataset.py`, AutoTrain configs, `train_sft.py`.

## 2. Data assembly & audit
- Merge multiple collections → de-duplicate on decision identity → split by hand
  so there is no train/test leakage.
- **Prompt-distribution normalization:** strip solver-only side info (equity, EV,
  range stats) so solver records match the live prompt distribution.
- **Chain-of-thought distillation:** `eval/generate_reasoning_traces.py` shows a
  teacher model each spot *plus the gold action* and asks only for justification.
- **Hand-class audit:** reject CoT traces whose stated hand class contradicts the
  actual hole-cards+board (rejects 21.7% of solver CoT).

## 3. Fine-tuning (`scripts/`, `configs/`)
- Base: Llama-3.1-8B-Instruct. LoRA (high rank in the final PokerLlama-4 run),
  bf16, paged 8-bit AdamW, cosine schedule, loss on assistant tokens only.
- Runs via SLURM (`*.sbatch`) on an H100 cluster, or HF AutoTrain
  (`configs/autotrain-config*.yml`), merge-and-push to the HF Hub on completion.
- `smoke_finetune.py` is a tiny end-to-end fine-tune to validate the path.

## 4. Inference & play
- `gtowizard_live_play_local_model.py` — load a local HF causal LM, play HU 200BB
  vs GTO Wizard. Robust: retries illegal actions with a correction message,
  drains/force-terminates zombie hands on startup and after errors, reconciles
  local stats against the server's AIVAT-based `/results`.
- `gtowizard_live_play_api_model.py` — same loop with an API model, optional
  preflop GTO-chart routing.
- `gtowizard_live_play_v2_json_pipeline.py` — strict JSON-in/JSON-out harness for
  controlled experiments.
- `livesolver_bench.py` — plays vs GTO Wizard using *solver-true* postflop strategy
  from `LiveSolver` (the upper-bound reference policy).
- `llm_vs_llm.py` — heads-up self-play between any two agents (HF / Anthropic /
  OpenAI) on the `rlcard` simulator, with an EV-adjustment control variate.

## 5. Evaluation (`eval/`)
- **Track A (offline):** `gto_dataset_eval_local_models.py` /
  `gto_dataset_eval_api_models.py` run inference over the held-out split and dump
  per-decision predictions to `eval/results/*.jsonl`.
  `gto_dataset_eval_analyze.py` scores them (type/direction accuracy, bet error,
  Wilson CIs, McNemar paired tests) — **runs offline from the committed dumps.**
- **Track B (live):** self-play bb/100 with 95% CIs, sharded over thousands of
  hands (`scripts/selfplay_*.sbatch`).

## Import-path note
The root entry scripts insert `researcher-api-client/src` onto `sys.path` and
import `models`, `prompt_formatter`, `utils` as top-level modules. That is why the
entry scripts and `researcher-api-client/` are kept as siblings at the repo root
rather than nested under a package directory.
