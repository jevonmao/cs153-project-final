# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

All Python work runs inside the `pokerLLM` conda environment (Python 3.11):

```bash
conda activate pokerLLM
```

The `researcher-api-client` sub-package targets Python 3.13+ and uses `uv`. For running `main.py` / `collect_data.py` standalone:

```bash
cd researcher-api-client && uv sync
cd src && uv run python -m main --key $RESEARCHER_API_KEY --agent-type allin --num-hands 10
```

Lint (ruff, configured in `researcher-api-client/pyproject.toml`, line-length 120):

```bash
cd researcher-api-client && uv run ruff check src/
```

API key is read from env var `RESEARCHER_API_KEY` by all entrypoints.

## Running the LLM benchmark

```bash
# Basic run (appends to HUNL200BB.log, writes full API JSON to HUNL200BB_api.jsonl)
python gtowizard_live_play_local_model.py

# With options
python gtowizard_live_play_local_model.py --concurrency 4 --temperature 0.1 --max-new-tokens 32 --debug
```

`--concurrency` controls hands in-flight simultaneously. The model is shared and GPU inference is always serialised via `_model_lock`; concurrency only overlaps HTTP wait with inference. Default is 1.

## Data Collection

`researcher-api-client/src/collect_data.py` plays hands against GTO Wizard AI and writes:
- `hands.jsonl` — raw hand logs, one JSON object per line
- `gtow_examples.jsonl` — GTO Wizard's labeled decisions (training examples)

```bash
cd researcher-api-client/src

# Quick smoke test
uv run python collect_data.py --key $RESEARCHER_API_KEY --num-hands 5 --num-concurrent-hands 1

# Full collection
uv run python collect_data.py --key $RESEARCHER_API_KEY --num-hands 50000 --output-dir data
```

`collect_data.py` applies the pre-action state correction (`src/spot_state.py`)
at write time, so a fresh `gtow_examples.jsonl` is training-ready. The
versioned data files (`gtow_examples_vN.jsonl`, `training_vN/`) are curated by
hand — see `src/data/README.md` for the inventory and naming convention.
**Train on `gtow_examples_v4.jsonl` / `training_v4/` (current canonical** —
60,689 decisions / 16,938 hands, the v3 collection merged with the second
`raw_100k` collection).

### Merging collections & CoT distillation

- `researcher-api-client/scripts/merge_gtow_examples.py` — safely merges
  several corrected `gtow_examples` files into one (schema-validate, dedup on
  decision identity, refuse `*_uncorrected`, warn on hand_id range overlap).
  `gtow_examples_v4.jsonl` was produced this way from v3 + `raw_100k`.
- `eval/generate_reasoning_traces.py` — teacher pipeline for chain-of-thought
  distillation: shows DeepSeek-V4-Pro (Azure) each spot **plus the gold solver
  action** and asks only for the justification ("teacher forcing"), so every
  trace supports the correct move. Reads a `training_vN/` ShareGPT split,
  writes a resumable trace JSONL + optional assembled CoT training file.
  Provider/retry plumbing is shared with the benchmark via `eval/llm_api_client.py`.

### GTO Action Labels

| Token | Meaning |
|-------|---------|
| `f` | Fold |
| `c` | Call |
| `k` | Check |
| `bX` | Bet/raise of X chips cumulative (e.g. `b300`) |
| `_` | End of street separator |

## Fine-tuning

Primary path: **AutoTrain Advanced on HF-hosted Spaces GPU**.  Three scripts
under `researcher-api-client/scripts/`:

1. `prepare_training_data.py` — converts a corrected `gtow_examples_vN.jsonl`
   into ShareGPT JSONL under `src/data/training_vN/{train,val,test}.jsonl`
   (split by `hand_id`, no leakage).
2. `push_hub_dataset.py` — converts those JSONL splits to the HF `messages`
   format and pushes them as a private HF Hub dataset.
3. `autotrain-config.yml` — AutoTrain config: Llama-3.1-8B-Instruct + LoRA,
   merge-and-push to Hub on completion.

`scripts/train_sft.py` remains as a local-only fallback (TRL + PEFT,
documented in `notes/plan-finetune-llama-3.1-8b.md`).

### One-time setup

```bash
conda activate pokerLLM
pip install autotrain-advanced            # AutoTrain CLI
hf auth login                              # token must have write scope
```

### Launch flow

```bash
cd researcher-api-client

# 1) Push the local JSONL splits to the Hub as a `messages`-format dataset.
python scripts/push_hub_dataset.py --repo-id jevonmao/gtow-llama-sft

# 2) Edit autotrain-config.yml if you want a different backend GPU.
#    Defaults to spaces-a10g-large (~$1.05/hr, ~8h for the full run).

# 3) Submit the job.  AutoTrain spins up the Space, streams logs, and
#    pushes the merged model to jevonmao/llama31-8b-gtow-lora on completion.
autotrain --config scripts/autotrain-config.yml
```

After the job finishes the merged model is on the Hub and works untouched by
`gtowizard_live_play_local_model.py`:

```bash
python gtowizard_live_play_local_model.py --model jevonmao/llama31-8b-gtow-lora
```

The system prompt in `gtowizard_live_play_local_model.py:40` matches the training data verbatim
and AutoTrain applies Llama-3.1's built-in chat template, so train/inference
parity is preserved.

Defaults in `autotrain-config.yml`: 3 epochs, lr 2e-4, LoRA r=16/α=32, bf16,
paged AdamW 8-bit, max seq-len 1024, effective batch 16, `merge_adapter:
true`. Fits a 24 GB GPU; A100-large finishes in ~3-4 h, A10-large in ~7-9 h.

## LiveSolver (postflop GTO)

`LiveSolver` wraps a Rust CFR solver as a long-lived subprocess for postflop
GTO queries. Used by `livesolver_bench.py` to play HU 200BB against GTO
Wizard with solver-true postflop strategy (and a fixed simple preflop policy).

### Install

```bash
pip install -e /path/to/postflop-solver
# In the postflop-solver repo:
cargo build --release --example live_solver
```

`LiveSolver()` auto-detects `target/release/examples/live_solver` from CWD,
or pass `LiveSolver("explicit/path")`. Raises `FileNotFoundError` if missing.

### Lifecycle

```python
from solver_wrapper import LiveSolver, LiveSolverError

solver = LiveSolver()
solver.solve("4BP", ["Kh", "7d", "2c"])  # blocks until convergence
result = solver.query()                   # navigate game tree
print(result.best_action())
solver.close()                            # always shut down
```

### Matchups (HU 200BB, SB vs BB; SB is IP postflop)

| Matchup | Scenario              | Starting pot | Eff. stack | Avg solve |
|---------|-----------------------|--------------|------------|-----------|
| SRP     | SB raises, BB calls   | 500 (5BB)    | 19,750     | ~140s     |
| 3BP     | BB 3-bets, SB calls   | 2,000 (20BB) | 19,000     | ~12s      |
| 4BP     | SB 4-bets, BB calls   | 5,000 (50BB) | 17,500     | ~1.5s     |

### `solver.solve(matchup, board)` → `SolveResult`

`matchup ∈ {"SRP","3BP","4BP"}`, `board` = 3 flop cards (rank+suit,
case-insensitive). Must be called before any `query()`.

### `solver.query(...)` → `QueryResult`

All args optional. No-arg returns flop root.

```python
result = solver.query(
    flop_actions  = [],    # list[str]
    turn          = None,  # str like "3h" once turn dealt
    turn_actions  = [],
    river         = None,
    river_actions = [],
    hole_cards    = None,  # "AhKd" — note only, no strategy change
)
```

Both players must act on a street before the next card is dealt — a single
`"check"` covers only OOP; the street ends after IP also acts.

Accepted action strings (all variants OK):

```
check  / x
fold   / f
call
allin  / "all in" / shove
bet 1650 | bet_1650 | bet 33% | bet 16.5BB   # chips / pot% / BB (1 BB = 100)
raise to 11250 | raise_to_11250 | raise to 33%
```

Nearest-available-size snapping happens automatically; a note is appended.

### Result objects

```python
@dataclass
class QueryResult:
    matchup: str
    board_canonical: list[str]
    to_act: str            # "OOP" or "IP"
    pot_chips: int
    eff_stack_chips: int
    spr: float
    actions: list[ActionFrequency]
    range_advantage: str   # "OOP"/"IP"/"EVEN"
    nut_advantage: str
    oop_stats: RangeStats
    ip_stats: RangeStats
    notes: list[str]
    def best_action(self) -> ActionFrequency: ...
    def sample_action(self, rng=None) -> ActionFrequency: ...

@dataclass
class ActionFrequency:
    action: str            # raw label e.g. "bet_1650"
    action_type: str       # check|bet|raise|call|fold|allin
    amount_chips: int | None
    amount_bb: float | None
    amount_pct_pot: float | None
    frequency: float       # 0.0–1.0

@dataclass
class RangeStats:
    range_eq: float        # weighted mean equity
    nut: float             # eq > 0.85
    strong: float          # eq > 0.65
    marginal: float        # eq > 0.40
    weak: float            # eq > 0.20
    air: float             # eq ≤ 0.20
```

### Errors

`LiveSolverError` is raised when:
- An action string is not available at the current node (e.g. two bets in a row).
- A turn/river card is provided but the game is not at a chance node (street incomplete).
- The solver subprocess closes unexpectedly.
- `query()` is called before `solve()`.

## Architecture

### Two entry-point layers

1. **`gtowizard_live_play_local_model.py`** (repo root) — the primary script. Loads a HuggingFace causal LM (`bfloat16`, `device_map="auto"` for GPU), plays hands against the GTO Wizard API using the LLM for decisions, runs indefinitely until Ctrl+C. Appends to `HUNL200BB.log` and `HUNL200BB_api.jsonl` across restarts.

2. **`researcher-api-client/src/`** — async benchmark harness used for rule-based agents (no LLM). `main.py` is the Fire CLI; `collect_data.py` writes `hands.jsonl` / `gtow_examples.jsonl`.

`gtowizard_live_play_local_model.py` inserts `researcher-api-client/src` at the front of `sys.path` and imports `models`, `prompt_formatter`, and `utils` as top-level modules (no `src.` prefix).

### Data flow in `gtowizard_live_play_local_model.py`

```
POST /hands  →  GameServiceResponse
  └─ loop until is_hand_over:
       format_prompt(gsr)  →  LLM (_llm_act)  →  parse_action_input  →  _normalize_act
       POST /hands/{id}/act  →  GameServiceResponse  →  _log_api_response (jsonl)
```

`_llm_act` retries up to 3× on parse failure or illegal/out-of-range action, feeding the error back as a correction message in the chat history before each retry. On exhaustion it falls back to the safest legal action (`check > call > fold`).

`_normalize_act` returns `(ActRequest, error_str | None)` — it never raises. Bet amounts are clamped to `[raise_range.min, min(raise_range.max, hero.stack)]`.

On startup, `_resume_in_progress` calls `GET /hands/in-progress` and finishes any open hands before launching worker threads.

### Key modules in `researcher-api-client/src/`

- **`models.py`** — Pydantic models mirroring the API schema. `NewHandRequest.game_name` is `Literal["HUNL 200BB"]` (only valid value the API accepts).
- **`prompt_formatter.py`** — `format_prompt(gsr)` reconstructs a full NL hand narrative from `action_history` tokens + board cards + blinds. The prompt tail always includes hero stack, legal actions, and bet range. `parse_action_input` handles `raise/bet [by|to] N [chips]` variants.
- **`poker_agent.py`** — `PokerAgent` protocol + rule-based agents (`CheckCallAgent`, `AllinAgent`, `RandomUniformAgent`, `AlwaysFoldAgent`, `DataCollectionAgent`).
- **`utils.py`** — `is_engine_busy_exception`: returns True for HTTP 502/503/504 (used by tenacity retry in all HTTP clients).

### Logging

- `HUNL200BB.log` — human-readable, appended across restarts. Per-hand summary line format: `hand <id> | steps=N | win=±Xbb | aivat=±X || total=N bb/100=X aivat_avg=X || gen=Xs wait=Xs api=Xs hand=Xs`
- `HUNL200BB_api.jsonl` — one raw `GameServiceResponse` JSON per line, every API response (hand create, each act, resumed hands).

### Stats API (`GET /results`)

```bash
curl "https://researcher.gtowizard.com/results?game_name=HUNL+200BB&start_date=2026-05-12T00:00:00&end_date=2026-05-13T23:59:59" \
  -H "X-API-Key: $RESEARCHER_API_KEY"
```

Dates are UTC; if playing in evening local time span to the next UTC day. Key fields: `bb_per_100`, `aivat_score_bb_per_100`, `action_correction_bb_per_100`.

## Cluster (H100 / Omniva kubeconfig)

> This is a **separate cluster** from the SVL SLURM cluster reached via `ssh sc`
> (documented in `notes/svl-cluster-gpu-jobs.md`). That SVL workflow still
> applies for Titan RTX / 2080 Ti work via SSH. The cluster below is a distinct
> H100 environment accessed via `kubectl` — there is **no SSH** to it. Pick the
> one matching the host before suggesting commands.

### Environment

- **Cluster**: shared 32× H100 SLURM cluster, 4 nodes × 8 GPUs (H100 80GB HBM3).
- **My username on the cluster**: `jevon`
- **My home directory**: `/home/jevon` (on a shared Weka filesystem mounted on the login pod and all workers).
- **Access**: via Omniva-issued kubeconfig. Connection model is `kubectl exec` into my LoginSet pod; there is no SSH and no port-forward to external services.
- **My login pod selector**: `kubectl get pod -n slurm -l stanford/user=jevon`
- **Pod name pattern**: `slurm-login-jevon-<hash>`

### How to do anything compute-heavy

NEVER run training, evaluation, container pulls, or other GPU-bound work inside the login pod. The login pod is a small CPU shell with no GPU. All compute goes through `sbatch` to a SLURM partition. Single-node only.

#### Submitting a job

```bash
sbatch myjob.sbatch
squeue -u $USER        # see my queue
sacct -u $USER -S today
scancel <jobid>
```

#### sbatch template

```bash
#!/bin/bash
#SBATCH --partition=small        # see "Partitions" below
#SBATCH --gres=gpu:1             # request N GPUs (1–8)
#SBATCH --time=00:30:00          # max walltime; required
#SBATCH --output=%x-%j.out
#SBATCH --job-name=my-run

# ... my commands here ...
```

#### With a container (pyxis + enroot)

```bash
srun --gres=gpu:1 --cpus-per-task=16 \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  python train.py
```

**Two rules that will bite you if you skip them:**

- **Always pass `--cpus-per-task=16` on container jobs.** The first time an image is used on a worker, enroot builds a squashfs of it (~20 GB for PyTorch). That build is single-threaded by default and uses only the CPUs SLURM gave the job — with the default 2 CPUs, it takes ~30 minutes. With 16 CPUs, ~3 minutes. After the first build the squashfs is cached on that worker for free.
- **Image reference syntax rule.** For Docker Hub images use the **bare name** (`alpine:latest`, `python:3.12-slim`). For any other registry use the `<registry>#<path>` URI form (`nvcr.io#nvidia/pytorch:24.12-py3`). The specific combination `docker.io#library/<name>` breaks enroot's manifest pipeline (JSON parse error). NGC images are still preferred for ML work — they ship CUDA + NCCL + cuDNN matched to host drivers and avoid Docker Hub rate limits.

Common working images:
- `nvcr.io#nvidia/pytorch:24.12-py3` — PyTorch 2.x + CUDA + NCCL + most ML libs
- `nvcr.io#nvidia/cuda:12.6.0-base-ubuntu22.04` — minimal CUDA base
- `nvcr.io#nvidia/cuda:12.6.0-devel-ubuntu22.04` — has nvcc + headers for compiling

#### Sanity-check the cluster

If something feels broken, run this from the login pod to verify pyxis + container imports work end-to-end:

```bash
srun --partition=small --gres=gpu:1 --cpus-per-task=16 \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  python -c "import torch; print(torch.cuda.device_count())"
```

Should print `1`. If it hangs at `pyxis: importing` for more than ~5 min on the first run, ping the admin — the worker's enroot scratch directory may have lost its permissions.

### Partitions

| Partition | Max walltime | Use for |
|---|---|---|
| `small`  | 24h | single-GPU jobs, quick experiments |
| `medium` | 5d  | multi-GPU runs, longer training |
| `big`    | 5d  | large reserved slots — restricted access |

Default partition is `small`. If a longer run is needed, use `medium`.

### GPU-hour budget

I have a per-user GPU-hour cap enforced by SLURM QoS. When the cap is hit, new jobs queue indefinitely until reset.

```bash
sshare -u $USER                                    # remaining budget
sacctmgr show qos qos-$USER format=GrpTRESMins     # absolute cap (in minutes)
```

When suggesting workloads:
- Prefer fewer, larger jobs over many small ones (fewer prolog/epilog cycles).
- Check feasibility against the remaining budget before suggesting a sweep.
- Default to `--gres=gpu:1` unless multi-GPU is required; multi-GPU multiplies hour consumption.

### Storage

- `/home/jevon` — my primary workspace. Persistent across pods + nodes.
- `/home/_shared/models` — read-only shared HuggingFace cache. Use it if a model is already there before downloading.
- `/home/_shared/datasets` — read-only shared dataset cache.
- Soft cap is ~1 TB per user. Avoid hoarding checkpoints; delete or move old runs.

### Login-pod context

- Container runs as `root` by default. To act as me (so file ownership in `/home/jevon` is correct), run interactive shells via `runuser`:
  ```bash
  kubectl exec -it -n slurm <my-pod> -c login -- runuser -u jevon -- bash -l
  ```
- I have these pre-installed on the login pod: `python3`, `pip`, `uv`, `git`, `git-lfs`, `gh`, `rsync`, `aws` (CLI v2), `huggingface_hub[cli]`, `wandb`, `transformers`, `tokenizers`, `datasets`, `vim`, `tmux`, `htop`, `jq`.
- For heavy Python deps (torch, vllm, deepspeed, etc.), put them in the container image used by `srun --container-image=`, not on the login pod.

### Copying files

```bash
# from my laptop into my pod's home dir
kubectl cp local-file.py slurm/<my-pod>:/home/jevon/local-file.py -c login

# from pod back to laptop
kubectl cp slurm/<my-pod>:/home/jevon/results.tar.gz . -c login
```

### Constraints to remember when suggesting code

- **No SSH-into-the-cluster** patterns. No `ssh slurm-controller`, no rsync-over-ssh. All file movement uses `kubectl cp` or pulls/pushes via the network (HTTPS, S3, HF Hub).
- **No port-forwarding to external services.** I can't expose a Jupyter or TensorBoard port to the public internet. For interactive notebooks, run Jupyter inside an `srun --pty` session and port-forward via `kubectl port-forward <my-pod>` to my laptop only.
- **Single-node only.** The Stanford partitions (`small`, `medium`, `big`) all have `MaxNodes=1`. Don't suggest multi-node DDP. Use 1–8 GPUs on one node with `torchrun --standalone --nproc-per-node=N`.
- **No `sudo` on the login pod** (well, I'm root, but anything I install isn't persistent across pod restarts — bake into container images or use `pip install --user`).
- **All my actions on the cluster are audit-logged in Teleport.** Don't suggest probing other namespaces or other students' pods.

### Things that will likely come up

- **NCCL / multi-GPU**: the workers have RoCE v2 over 8× ConnectX-7 NDR (400 GbE). NCCL env is pre-injected by Kyverno policy on GPU jobs. Don't override `NCCL_IB_*` or `NCCL_SOCKET_IFNAME` unless I know what I'm doing.
- **Container caching**: enroot caches imported containers under `/run/enroot/${UID}` (per-job ephemeral). The first pull of a large image takes minutes; subsequent jobs reuse the cache for the duration of the worker pod's life.
- **Out-of-memory / OOM**: SLURM allocates the full node's memory by default when you take a GPU. If a job crashes with OOM, it's usually CUDA OOM (model too big for GPU memory), not host OOM.
