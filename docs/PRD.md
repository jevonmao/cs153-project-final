# Technical PRD (repository onboarding)

**Audience:** coding agents and LLMs that need accurate repository context.  
**Scope:** layout, modules, data contracts, control flow, and integration points only.

---

## 1. Repository layout

```
cs153-project/
├── PRD.md                          # this file
├── gtowizard_live_play_local_model.py                   # sync HTTP + HF LM; prepends researcher-api-client/src to sys.path
└── researcher-api-client/
    ├── API.md                      # human-readable HTTP surface (mirrors deployed OpenAPI)
    ├── pyproject.toml              # Python >=3.13; deps: httpx, tenacity, pydantic, fire, structlog, tqdm, …
    └── src/
        ├── main.py                 # async multi-hand benchmark (Fire CLI)
        ├── collect_data.py         # async data collection → jsonl
        ├── models.py               # pydantic types aligned with API JSON
        ├── prompt_formatter.py   # GameServiceResponse → NL prompt; NL → ActRequest
        ├── poker_agent.py          # PokerAgent protocol + rule-based agents
        └── utils.py                # is_engine_busy_exception for retries
```

`gtowizard_live_play_local_model.py` assumes `researcher-api-client/src` exists beside it and inserts that directory at the **front** of `sys.path` before importing `models`, `prompt_formatter`, `utils`.

---

## 2. External HTTP API (as used by this repo)

- **Base URL (default):** `https://researcher.gtowizard.com` (overridable via CLI / config in each entrypoint).
- **Auth header:** `X-API-Key: <key>` on all protected calls.
- **OpenAPI:** production serves `/openapi.json` (OAS 3.1); `researcher-api-client/API.md` is a condensed mirror.

### Endpoints touched by code in this repo

| Method | Path | Used in |
|--------|------|---------|
| `POST` | `/hands` | `main.py`, `collect_data.py`, `gtowizard_live_play_local_model.py` |
| `POST` | `/hands/{hand_id}/act` | same |
| `GET` | `/leaderboard`, `/winnings`, `/results`, `/hands/in-progress` | not wired in current Python entrypoints; documented in `API.md` only |

Request/response bodies for `/hands` and `/hands/{hand_id}/act` map directly to `NewHandRequest`, `GameServiceResponse`, and `ActRequest` in `models.py`.

---

## 3. Pydantic models (`src/models.py`)

- **`GameModel`:** `game_id`, `game_name`, `game_format`, `starting_stack`, `blinds`, `stack_reset_per_hand`.
- **`Player`:** `name`, `stack`, `position`, `hole_cards` (`str | None`). Hero is identified in formatter logic as the player with **non-null** `hole_cards`.
- **`GameState`:** `street` ∈ `preflop|flop|turn|river`; `common_pot`, `total_pot`, `board_cards` (concatenated card string); `is_hand_over`; `players`; `legal_actions` (subset of `f`,`c`,`k`,`b`); `raise_range` (`ActionRange | null`, relevant when betting); `action_history` (token list, see §5); `has_gto_wizard_folded`; `winnings`, `aivat_score` (`float | null` when hand incomplete).
- **`GameServiceResponse`:** `hand_id`, `game`, `game_state`.
- **`ActRequest`:** `action` ∈ `f|k|c|b`; `amount` **required** iff `action == "b"` (validator enforces).
- **`NewHandRequest`:** `game_name` is **Literal** `"HUNL 200BB"` only (matches OpenAPI const in this client).

---

## 4. Action history encoding (`GameState.action_history`)

Tokens are strings:

| Token | Meaning |
|-------|---------|
| `"_"` | End of betting round (street separator). |
| `"f"` | Fold |
| `"c"` | Call |
| `"k"` | Check |
| `"bX"` | Bet/raise to cumulative size `X` on the current round (e.g. `"b300"`). |

`prompt_formatter` reconstructs street narratives from this list plus `board_cards`, blinds, and player positions.

---

## 5. Prompt layer (`src/prompt_formatter.py`)

- **`format_prompt(response: GameServiceResponse) -> str`**  
  Builds a single NL user prompt for the hero. Raises if no player has `hole_cards` (no hero).

- **`parse_action_input(action_str, response) -> ActRequest`**  
  Case-insensitive NL → `ActRequest`. Recognizes check/k, call/c, fold/f, `bet|raise|b <num>`, and all-in synonyms mapping to `raise_range.max` when applicable. Requires `response.game_state.raise_range` for all-in path.

- **`pokerbench_instruction_as_user_prompt(instruction: str) -> str`**  
  Strips whitespace; documents equivalence between static PokerBench `instruction` strings and `format_prompt` output for the same underlying state (not used by live `gtowizard_live_play_local_model.py` today).

---

## 6. Agents (`src/poker_agent.py`)

- **`PokerAgent` protocol:** `async def act(self, game_state: GameServiceResponse) -> ActRequest`.
- Implementations: `CheckCallAgent`, `AllinAgent`, `RandomUniformAgent`, `AlwaysFoldAgent`, `DataCollectionAgent` (mixed policy for coverage).

`main.py` and `collect_data.py` resolve agent classes from string keys / fixed imports; they never call `format_prompt` (state is structured JSON end-to-end).

---

## 7. Benchmark runner (`src/main.py`)

- **Async** `httpx.AsyncClient` with `base_url`, `X-API-Key`, timeout `180`, connection limits derived from `num_concurrent_hands`.
- **`BenchmarkRunner._post`:** wrapped with `tenacity`: retries only when `utils.is_engine_busy_exception` (HTTP 502, 503, 504).
- **Hand loop:** `_create_new_hand()` → `while not game_state.is_hand_over:` `_act(hand_id, game_service_response)` where `_act` asks the agent for `ActRequest`, POSTs to `/hands/{hand_id}/act`, parses JSON to new `GameServiceResponse`.
- **CLI:** `Fire` → `asyncio.run(main(...))` with args `key`, `num_concurrent_hands`, `agent_type`, `num_hands`, `url`, `game`.

---

## 8. Data collection (`src/collect_data.py`)

- Same HTTP + retry pattern as `main.py` but agent is **`DataCollectionAgent`**.
- Writes **`hands.jsonl`**: each line is JSON from `HandRecord.to_dict()` (hand metadata, list of steps with `state_before` / `state_after` as dumped `GameState`, `agent_action`).
- Writes **`gtow_examples.jsonl`**: derived GTO decision examples via `HandRecord.extract_gtow_examples()`.

---

## 9. Live LM script (`gtowizard_live_play_local_model.py`, repo root)

- **Sync** `httpx.Client`, same default base URL and `X-API-Key`; `_post_json` uses the same `tenacity` + `is_engine_busy_exception` policy as async clients.
- **Control flow:**  
  `POST /hands` with `NewHandRequest.model_dump()` → `GameServiceResponse(**json)` → loop until `game_state.is_hand_over`: build user text with **`format_prompt(gsr)`**, chat-template + `model.generate`, decode **only new tokens**, strip optional **`<action>...</action>`** substring, **`parse_action_input`**, **`_normalize_act`** (legal set + bet clamp to `raise_range`), `POST /hands/{hand_id}/act` with `act.model_dump(exclude_none=True)`.
- **CLI flags:** `--key` / env `RESEARCHER_API_KEY`, `--url`, `--game` (choices `HUNL 200BB`), `--model`, `--seed`, `--max-new-tokens`, `--temperature`.
- **LM deps:** not in `researcher-api-client/pyproject.toml`; runtime needs `torch`, `transformers` in addition to that package’s deps.

---

## 10. Retry predicate (`src/utils.py`)

```python
is_engine_busy_exception(exc) -> bool
```

True iff `exc` is `httpx.HTTPStatusError` and status ∈ {502, 503, 504}. Used by `tenacity` `retry_if_exception` in `main.py`, `collect_data.py`, and `gtowizard_live_play_local_model.py`.

---

## 11. Extension points (technical)

- New **`PokerAgent`:** implement protocol in `poker_agent.py`, register in `main.py`’s `_SUPPORTED_AGENTS` if exposed via CLI.
- Alternate LM policy in **`gtowizard_live_play_local_model.py`:** replace `_llm_act` or the tokenizer/model load block; keep `format_prompt` / `parse_action_input` if preserving API alignment.
- Additional HTTP routes: add typed wrappers next to existing `_post` patterns; extend `API.md` and `models.py` if new schemas appear in `/openapi.json`.

---

## 12. Known coupling / assumptions

- **`gtowizard_live_play_local_model.py`** imports `models` and `prompt_formatter` as **top-level** modules; they must remain importable when `researcher-api-client/src` is the first `sys.path` entry (no package `src.` prefix).
- **`NewHandRequest.game_name`** is fixed to `HUNL 200BB` in code and schema; changing the API enum requires updating `models.py`, CLI choices, and any hardcoded strings.
- **`parse_action_input`** is strict; malformed LM output surfaces as `ValueError` with embedded raw generation string in the exception chain from `_llm_act`.
