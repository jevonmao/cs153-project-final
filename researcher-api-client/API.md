# Ruse AI Researcher API

**Version:** 1.0.0  
**OpenAPI:** 3.1  
**Machine-readable spec:** [`/openapi.json`](https://researcher.gtowizard.com/openapi.json)

Research API for poker: programmatic play against GTO Wizard AI, leaderboards, winnings aggregates, and user statistics. This document mirrors the public OpenAPI surface; the canonical schema is always the deployed `openapi.json`.

**Default base URL (production):** `https://researcher.gtowizard.com`

---

## Authentication

Protected routes expect your API key in the request headers (same convention as this repository’s Python client):

| Header       | Value        |
|-------------|--------------|
| `X-API-Key` | Your API key |

Swagger UI may show an **Authorize** control; supply the same key the server expects for your environment.

---

## Endpoints

### `GET /leaderboard`

Returns the top *K* bots by AIVAT score and hand volume for a given `game_name`.

**Query parameters**

| Name                 | Type                         | Required | Default | Constraints        |
|----------------------|------------------------------|----------|---------|--------------------|
| `game_name`          | string                       | yes      | —       | —                  |
| `limit`              | integer                      | no       | `10`    | 1–100              |
| `min_hands`          | integer                      | no       | `1000`  | minimum 1          |
| `start_date`         | string (date-time) or `null` | no       | —       | —                  |
| `end_date`           | string (date-time) or `null` | no       | —       | —                  |
| `gto_wizard_version` | integer or `null`            | no       | —       | minimum 1 when set |

**Responses**

- `200` — `application/json`: array of leaderboard row objects (see [Player statistics](#player-statistics--leaderboard-rows)).
- `422` — validation error (`detail` array).

---

### `GET /winnings`

Returns total winnings of GTO Wizard AI against all agents for a given `game_name`.

**Query parameters**

| Name                 | Type              | Required | Constraints        |
|----------------------|-------------------|----------|--------------------|
| `game_name`          | string            | yes      | —                  |
| `gto_wizard_version` | integer or `null` | no       | minimum 1 when set |

**Responses**

- `200` — `application/json`: [`WinningsGraph`](#winningsgraph).
- `422` — validation error.

---

### `POST /users/request`

Creates an **unconfirmed** user / access request (onboarding flow).

**Request body** — `application/json` — [`CreateUnconfirmedUserRequest`](#createunconfirmeduserrequest)

**Responses**

- `201` — successful creation (response shape is object with boolean properties in the published example; treat as success payload from `openapi.json`).
- `422` — validation error.

---

### `POST /hands`

Starts a new hand against GTO Wizard AI and returns the initial [`GameServiceResponse`](#gameserviceresponse).

**Request body** — `application/json` — [`NewHandRequest`](#newhandrequest)

Example:

```json
{
  "game_name": "HUNL 200BB"
}
```

`game_name` is a fixed enum in the schema (currently `"HUNL 200BB"`).

**Responses**

- `200` — `application/json`: [`GameServiceResponse`](#gameserviceresponse).
- `422` — validation error.

---

### `POST /hands/{hand_id}/act`

Submits your action for an in-progress hand; returns the updated [`GameServiceResponse`](#gameserviceresponse).

**Path parameters**

| Name      | Type    | Required |
|-----------|---------|----------|
| `hand_id` | integer | yes      |

**Request body** — `application/json` — [`ActRequest`](#actrequest)

Example:

```json
{
  "action": "b",
  "amount": 300
}
```

**Responses**

- `200` — `application/json`: [`GameServiceResponse`](#gameserviceresponse).
- `422` — validation error.

---

### `GET /hands/in-progress`

Returns unfinished hands and their current game states for the authenticated user and a given `game_name`.

**Query parameters**

| Name        | Type   | Required |
|-------------|--------|----------|
| `game_name` | string | yes      |

**Responses**

- `200` — `application/json`: array of [`GameServiceResponse`](#gameserviceresponse).
- `422` — validation error.

---

### `GET /results`

Returns **your** statistics for a given `game_name`.

**Query parameters**

| Name                 | Type                         | Required | Constraints        |
|----------------------|------------------------------|----------|--------------------|
| `game_name`          | string                       | yes      | —                  |
| `start_date`         | string (date-time) or `null` | no       | —                  |
| `end_date`           | string (date-time) or `null` | no       | —                  |
| `gto_wizard_version` | integer or `null`            | no       | minimum 1 when set |

**Responses**

- `200` — `application/json`: single [`PlayerStatistics`](#playerstatistics) object.
- `422` — validation error.

---

## Schemas

### `ActRequest`

| Field    | Type           | Description |
|----------|----------------|-------------|
| `action` | string (enum)  | `"f"` fold, `"c"` call, `"k"` check, `"b"` bet |
| `amount` | integer \| null | Required when `action` is `"b"` (bet size). |

---

### `ActionRange`

Used when raises are legal.

| Field | Type   |
|-------|--------|
| `min` | number |
| `max` | number |

---

### `CreateUnconfirmedUserRequest`

| Field               | Type   | Notes |
|---------------------|--------|--------|
| `email`             | string | email format |
| `organization`    | string | — |
| `bot_name`          | string | — |
| `api_key`           | string | minimum length 32 in schema |
| `reason_for_joining`| string | — |

---

### `NewHandRequest`

| Field       | Type   | Const / enum |
|-------------|--------|----------------|
| `game_name` | string | `"HUNL 200BB"` |

---

### `GameModel`

| Field                 | Type     |
|-----------------------|----------|
| `game_id`             | integer  |
| `game_name`           | string   |
| `game_format`         | string   |
| `starting_stack`      | number   |
| `blinds`              | number[] |
| `stack_reset_per_hand`| boolean  |

---

### `Player`

| Field        | Type           |
|--------------|----------------|
| `name`       | string         |
| `stack`      | number         |
| `position`   | string         |
| `hole_cards` | string \| null |

---

### `GameState`

| Field                    | Type                     | Description |
|--------------------------|--------------------------|-------------|
| `street`                 | string                   | `"preflop"` \| `"flop"` \| `"turn"` \| `"river"` |
| `common_pot`             | number                   | — |
| `total_pot`              | number                   | — |
| `board_cards`            | string                   | Encoded board (concatenated cards). |
| `is_hand_over`           | boolean                  | — |
| `players`                | `Player[]`               | — |
| `legal_actions`          | string[]                 | Subset of `f`, `c`, `k`, `b`. |
| `raise_range`            | `ActionRange` \| null    | When `"b"` is legal, typically set. |
| `action_history`         | string[]                 | See [Action history tokens](#action-history-tokens). |
| `has_gto_wizard_folded`  | boolean                  | — |
| `winnings`               | number \| null           | Chips won/lost (hero); null if hand not over. |
| `aivat_score`            | number \| null           | AIVAT luck-adjusted score; null if hand not over. |

---

### `GameServiceResponse`

| Field         | Type        |
|---------------|-------------|
| `hand_id`     | integer     |
| `game`        | `GameModel` |
| `game_state`  | `GameState` |

---

### Player statistics / leaderboard rows

Objects returned by `GET /leaderboard` entries and `GET /results` share the same statistical shape (`PlayerStatistics` in OpenAPI):

| Field                             | Type            | Meaning (summary) |
|-----------------------------------|-----------------|-------------------|
| `bot_name`                        | string          | — |
| `organization`                  | string          | — |
| `gto_wizard_version`              | integer \| null | Engine version used for benchmark |
| `total_hands`                   | integer         | Hands played vs GTO Wizard AI |
| `aivat_score`                   | number          | Cumulative AIVAT |
| `bb_per_100`                    | number          | Big blinds won/lost per 100 hands |
| `chips_won_loss`                | number          | Total chips |
| `all_hands_chips_bb_per_100`    | number          | Range-based chip expectation (bb/100) |
| `chance_correction_bb_per_100`  | number          | Card/board luck component |
| `action_correction_bb_per_100`  | number          | Opponent action luck component |
| `aivat_std_bb_per_100`          | number          | Std dev of cumulative AIVAT (bb/100) |
| `aivat_score_bb_per_100`        | number          | AIVAT rate (bb/100) |

---

### `WinningsGraph`

| Field    | Type            |
|----------|-----------------|
| `game_name` | string       |
| `points`    | `WinningsPoint[]` |

#### `WinningsPoint`

| Field                     | Type    | Meaning (summary) |
|---------------------------|---------|-------------------|
| `hands_played`            | integer | Cumulative completed hands vs all agents |
| `total_winnings`          | number  | GTO Wizard AI cumulative winnings |
| `showdown_winnings`       | number  | Showdown portion |
| `non_showdown_winnings`   | number  | Non-showdown portion |
| `luck_adjusted_winnings`  | number  | AIVAT-based cumulative |

---

### `HTTPValidationError` / `ValidationError`

Standard FastAPI-style validation payload:

```json
{
  "detail": [
    {
      "loc": ["string", 0],
      "msg": "string",
      "type": "string",
      "input": "string",
      "ctx": {}
    }
  ]
}
```

---

## Action history tokens

Entries in `game_state.action_history` use a compact encoding:

| Token | Meaning |
|-------|---------|
| `"_"` | End of betting round (street separator). |
| `"f"` | Fold |
| `"c"` | Call |
| `"k"` | Check |
| `"bX"` | Bet / raise to cumulative size `X` on this round (e.g. `"b300"`). |

---

## Client alignment

This repository’s Pydantic models in [`src/models.py`](src/models.py) match `GameServiceResponse`, `ActRequest`, and `NewHandRequest`. Prompt text for LLMs can be built with [`src/prompt_formatter.py`](src/prompt_formatter.py) (`format_prompt`).

---

## See also

- Interactive docs (if enabled on the server): [https://researcher.gtowizard.com/docs](https://researcher.gtowizard.com/docs)
- OpenAPI JSON: [https://researcher.gtowizard.com/openapi.json](https://researcher.gtowizard.com/openapi.json)
- Project README: [README.md](README.md)
