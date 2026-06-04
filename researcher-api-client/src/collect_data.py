"""Data collection script for GTO Wizard training data.

Plays hands with a mixed coverage strategy and writes two output files:
  <output_dir>/hands.jsonl        — raw hand logs, one JSON object per line
  <output_dir>/gtow_examples.jsonl — GTO Wizard's labeled decisions

Usage:
    cd src && uv run python collect_data.py --key YOUR_API_KEY
    cd src && uv run python collect_data.py --key YOUR_API_KEY --num-hands 50000 --output-dir data
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, cast

import httpx
import structlog
from fire import Fire
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt, wait_exponential
from tqdm.asyncio import tqdm

from models import ActRequest, GameServiceResponse, GameState, NewHandRequest
from poker_agent import DataCollectionAgent
from spot_state import to_pre_action_state
from utils import is_engine_busy_exception

_DEFAULT_GAME_NAME = "HUNL 200BB"
_DEFAULT_API_URL = "https://researcher.gtowizard.com"
_DEFAULT_NUM_CONCURRENT_HANDS = 5
_DEFAULT_NUM_HANDS = 50_000
_DEFAULT_OUTPUT_DIR = "data"
_DEFAULT_INTER_HAND_DELAY = 0.2

logger = structlog.get_logger(__name__)
logging.getLogger("httpx").disabled = True


# ---------------------------------------------------------------------------
# History utilities
# ---------------------------------------------------------------------------


def _gtow_position(gs: GameState) -> str | None:
    """Return GTO Wizard's position (the player whose hole cards we cannot see)."""
    for player in gs.players:
        if player.hole_cards is None:
            return player.position
    return None


def _gtow_hole_cards_at_showdown(gs: GameState, gtow_pos: str | None) -> str | None:
    """Return GTO Wizard's hole cards from the final state if it went to showdown."""
    if gtow_pos is None:
        return None
    for player in gs.players:
        if player.position == gtow_pos and player.hole_cards is not None:
            return player.hole_cards
    return None


# ---------------------------------------------------------------------------
# Per-hand data structures
# ---------------------------------------------------------------------------


@dataclass
class HandStep:
    seq: int
    history_before: list[str]
    state_before: GameState
    action: ActRequest
    history_after: list[str]
    state_after: GameState


@dataclass
class HandRecord:
    hand_id: int
    timestamp: str
    game_info: dict
    steps: list[HandStep] = field(default_factory=list)
    final_state: GameState | None = None
    winnings: float | None = None
    aivat_score: float | None = None

    def add_step(
        self,
        state_before: GameServiceResponse,
        action: ActRequest,
        state_after: GameServiceResponse,
    ) -> None:
        self.steps.append(
            HandStep(
                seq=len(self.steps),
                history_before=list(state_before.game_state.action_history),
                state_before=state_before.game_state,
                action=action,
                history_after=list(state_after.game_state.action_history),
                state_after=state_after.game_state,
            )
        )

    def finalize(self, final_response: GameServiceResponse) -> None:
        gs = final_response.game_state
        self.final_state = gs
        self.winnings = gs.winnings
        self.aivat_score = gs.aivat_score

    def _agent_metadata(self) -> dict:
        if not self.steps:
            return {"position": None, "hole_cards": None}
        for player in self.steps[0].state_before.players:
            if player.hole_cards is not None:
                return {"position": player.position, "hole_cards": player.hole_cards}
        return {"position": None, "hole_cards": None}

    def to_dict(self) -> dict:
        agent = self._agent_metadata()
        return {
            "hand_id": self.hand_id,
            "timestamp": self.timestamp,
            "game_info": self.game_info,
            "agent_position": agent["position"],
            "agent_hole_cards": agent["hole_cards"],
            "winnings": self.winnings,
            "aivat_score": self.aivat_score,
            "steps": [
                {
                    "seq": s.seq,
                    "history_before": s.history_before,
                    "state_before": s.state_before.model_dump(mode="json"),
                    "agent_action": s.action.model_dump(),
                    "history_after": s.history_after,
                    "state_after": s.state_after.model_dump(mode="json"),
                }
                for s in self.steps
            ],
            "final_state": self.final_state.model_dump(mode="json") if self.final_state else None,
        }

    def extract_gtow_examples(self) -> list[dict]:
        """Extract every GTO Wizard decision from this hand as a training example.

        GTO Wizard's actions appear in two places:
          1. The initial state's action history — when GTO acts before us on the
             very first decision (e.g. SB opens preflop while we are BB).
          2. The delta between consecutive states we receive — after each of our
             actions, GTO may respond before the API hands control back to us.

        Each example records the public game state at the moment GTO decided plus
        the action it chose.  GTO's hole cards are included only for showdown hands.
        """
        if not self.steps:
            return []

        gtow_pos = _gtow_position(self.steps[0].state_before)
        gtow_cards = _gtow_hole_cards_at_showdown(self.final_state, gtow_pos) if self.final_state else None

        def make_example(gs: GameState, context_history: list[str], action: str) -> dict | None:
            # The GameState we can snapshot is POST-action — `total_pot`/`stacks`
            # already include the chips GTOW just committed. `to_pre_action_state`
            # rolls GTOW's own action increment back out so the record matches the
            # PRE-action state the live API serves at inference time. Without this
            # the snapshot leaks the label and the model learns (pot,stack)->action
            # instead of reading hole cards. See src/spot_state.py.
            #
            # `gs.street` / `gs.board_cards` are ALSO post-action: by the time the
            # API returns control to us, the engine has often advanced past the
            # street GTOW acted on (e.g. a GTOW preflop call ships back as
            # street='flop' with the flop already dealt). Derive both from
            # `context_history` instead — the count of `_` separators tells us
            # the street GTOW was actually on. Without this fix, ~37% of postflop
            # records ended up with the wrong street label and wrong board cards
            # in v3 (see scripts/rebuild_gtow_examples.py for the post-hoc fix).
            n_underscores = sum(1 for t in context_history if t == "_")
            street = ("preflop", "flop", "turn", "river")[min(n_underscores, 3)]
            n_cards = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]
            board_visible = (gs.board_cards or "")[: n_cards * 2]

            raw = {
                "hand_id": self.hand_id,
                "street": street,
                "board_cards": board_visible,
                "total_pot": gs.total_pot,
                "common_pot": gs.common_pot,
                "stacks": {p.position: p.stack for p in gs.players},
                "action_history": context_history,
                "gtow_position": gtow_pos,
                "gtow_action": action,
                "gtow_hole_cards": gtow_cards,
            }
            try:
                return to_pre_action_state(raw)
            except (ValueError, KeyError) as exc:
                logger.warning(
                    "pre-action correction failed — dropping example",
                    extra={"hand_id": self.hand_id}, exc_info=False,
                )
                logger.debug(f"correction error: {exc}")
                return None

        examples: list[dict] = []

        # 1. GTO actions already in the initial history (before our first turn).
        initial_history = self.steps[0].history_before
        for i, token in enumerate(initial_history):
            if token != "_":
                ex = make_example(
                    gs=self.steps[0].state_before,
                    context_history=initial_history[:i],
                    action=token,
                )
                if ex is not None:
                    examples.append(ex)

        # 2. GTO actions embedded in each action delta (after each of our moves).
        for step in self.steps:
            delta = step.history_after[len(step.history_before):]
            if len(delta) <= 1:
                continue  # nothing beyond our own action

            # delta[0] is our action; scan the rest for GTO's responses.
            for j, token in enumerate(delta[1:], start=1):
                if token != "_":
                    # context_history = history up to (but not including) GTO's action
                    context = step.history_before + delta[:j]
                    ex = make_example(gs=step.state_after, context_history=context, action=token)
                    if ex is not None:
                        examples.append(ex)

        return examples


# ---------------------------------------------------------------------------
# Collection runner
# ---------------------------------------------------------------------------


def _format_http_error(exc: httpx.HTTPStatusError) -> str:
    msg = exc.response.text.strip() or exc.response.reason_phrase
    return f"{exc.response.status_code} {msg}" if msg else str(exc.response.status_code)


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, Exception) and is_engine_busy_exception(exc)


def _log_retry(retry_state: RetryCallState) -> None:
    if retry_state.outcome is None or retry_state.next_action is None:
        return
    exc = retry_state.outcome.exception()
    wait = retry_state.next_action.sleep
    hand_id = retry_state.kwargs.get("hand_id")
    err = _format_http_error(exc) if isinstance(exc, httpx.HTTPStatusError) else str(exc)
    logger.info(f"{err}. Retrying in {wait:.2f}s", extra={"hand_id": hand_id, "attempt": retry_state.attempt_number})


_STATS_INTERVAL = 50


class DataCollectionRunner:
    def __init__(
        self,
        client: httpx.AsyncClient,
        agent: DataCollectionAgent,
        num_concurrent_hands: int,
        game_name: str,
        output_dir: Path,
        inter_hand_delay: float,
    ):
        self._client = client
        self._agent = agent
        self._game_name = game_name
        self._semaphore = asyncio.Semaphore(num_concurrent_hands)
        self._output_dir = output_dir
        self._inter_hand_delay = inter_hand_delay
        self._hands_file = output_dir / "hands.jsonl"
        self._examples_file = output_dir / "gtow_examples.jsonl"
        self._write_lock = asyncio.Lock()
        self._big_blind: float | None = None
        self._completed = 0
        self._failed = 0
        self._total_winnings: float = 0.0
        self._total_aivat: float = 0.0
        self._start_time: float = 0.0

    def _print_stats(self, *, final: bool = False) -> None:
        n = self._completed
        if n == 0:
            return
        bb = self._big_blind or 1.0
        bb100_winnings = (self._total_winnings / n) / bb * 100
        bb100_aivat = (self._total_aivat / n) / bb * 100
        elapsed = time.time() - self._start_time
        label = "Final stats" if final else f"Stats after {n} hands"
        logger.info(
            f"{label}: {n} ok, {self._failed} failed | "
            f"bb/100={bb100_winnings:+.1f} | aivat bb/100={bb100_aivat:+.1f} | "
            f"{elapsed:.0f}s elapsed"
        )

    @classmethod
    def from_config(
        cls,
        agent: DataCollectionAgent,
        api_url: str,
        key: str,
        num_concurrent_hands: int,
        game_name: str,
        output_dir: Path,
        inter_hand_delay: float,
    ) -> "DataCollectionRunner":
        limits = httpx.Limits(
            max_keepalive_connections=num_concurrent_hands,
            max_connections=num_concurrent_hands * 2,
        )
        client = httpx.AsyncClient(
            base_url=api_url,
            headers={"X-API-Key": key},
            timeout=180,
            limits=limits,
        )
        return cls(client, agent, num_concurrent_hands, game_name, output_dir, inter_hand_delay)

    async def __aenter__(self) -> "DataCollectionRunner":
        self._output_dir.mkdir(parents=True, exist_ok=True)
        await self._finish_in_progress_hands()
        return self

    async def __aexit__(self, *_) -> None:
        await self._client.aclose()

    async def _finish_in_progress_hands(self) -> None:
        """Finish any hands left open from a previous interrupted run."""
        try:
            response = await self._client.get("/hands/in-progress", params={"game_name": self._game_name})
            response.raise_for_status()
        except Exception as exc:
            logger.warning(f"Could not fetch in-progress hands: {exc}")
            return

        in_progress: list[GameServiceResponse] = [GameServiceResponse(**r) for r in response.json()]
        if not in_progress:
            return

        logger.info(f"Resuming {len(in_progress)} in-progress hand(s) from previous run")
        tasks = [asyncio.create_task(self._finish_hand(gsr)) for gsr in in_progress]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _finish_hand(self, current: GameServiceResponse) -> None:
        hand_id = current.hand_id
        record = HandRecord(
            hand_id=hand_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            game_info=current.game.model_dump(mode="json"),
        )
        try:
            while not current.game_state.is_hand_over:
                state_before = current
                action = await self._agent.act(state_before)
                current = await self._send_action(hand_id, action)
                record.add_step(state_before, action, current)
            record.finalize(current)
            await self._write_hand(record)
            logger.info(f"Finished resumed hand {hand_id}")
        except Exception as exc:
            logger.warning(f"Could not finish resumed hand {hand_id}: {exc}")

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(32),
        wait=wait_exponential(multiplier=2, min=2, max=32),
        before_sleep=_log_retry,
        reraise=True,
    )
    async def _post(self, url: str, json_data: dict, hand_id: int | None = None) -> httpx.Response:
        response = await self._client.post(url, json=json_data)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if not is_engine_busy_exception(exc):
                logger.error(
                    "Non-retryable API error",
                    extra={"hand_id": hand_id, "url": url, "status": exc.response.status_code, "body": exc.response.text},
                )
            raise
        return response

    async def _create_new_hand(self) -> GameServiceResponse:
        request = NewHandRequest(game_name=cast(Literal["HUNL 200BB"], self._game_name)).model_dump()
        response = await self._post("/hands", json_data=request)
        return GameServiceResponse(**response.json())

    async def _send_action(self, hand_id: int, action: ActRequest) -> GameServiceResponse:
        response = await self._post(f"/hands/{hand_id}/act", json_data=action.model_dump(), hand_id=hand_id)
        return GameServiceResponse(**response.json())

    async def _write_hand(self, record: HandRecord) -> None:
        examples = record.extract_gtow_examples()
        async with self._write_lock:
            with self._hands_file.open("a") as f:
                f.write(json.dumps(record.to_dict()) + "\n")
            if examples:
                with self._examples_file.open("a") as f:
                    for ex in examples:
                        f.write(json.dumps(ex) + "\n")

    async def _play_hand(self) -> bool:
        hand_id = None
        async with self._semaphore:
            try:
                if self._inter_hand_delay > 0:
                    await asyncio.sleep(self._inter_hand_delay)

                current = await self._create_new_hand()
                hand_id = current.hand_id
                if self._big_blind is None and len(current.game.blinds) >= 2:
                    self._big_blind = current.game.blinds[1]
                record = HandRecord(
                    hand_id=hand_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    game_info=current.game.model_dump(mode="json"),
                )

                while not current.game_state.is_hand_over:
                    state_before = current
                    action = await self._agent.act(state_before)
                    current = await self._send_action(hand_id, action)
                    record.add_step(state_before, action, current)

                record.finalize(current)
                await self._write_hand(record)

                async with self._write_lock:
                    self._completed += 1
                    self._total_winnings += record.winnings or 0.0
                    self._total_aivat += record.aivat_score or 0.0
                    if self._completed % _STATS_INTERVAL == 0:
                        self._print_stats()

                return True

            except httpx.HTTPStatusError as exc:
                logger.error(f"{_format_http_error(exc)} after exhausting retries", extra={"hand_id": hand_id})
                async with self._write_lock:
                    self._failed += 1
                if not is_engine_busy_exception(exc):
                    raise
                return False
            except Exception as exc:
                logger.error(f"Unexpected error: {exc}", extra={"hand_id": hand_id})
                async with self._write_lock:
                    self._failed += 1
                return False

    async def run(self, num_hands: int) -> None:
        logger.info(f"Collecting {num_hands} hands → {self._output_dir}")
        self._start_time = time.time()

        tasks = [asyncio.create_task(self._play_hand()) for _ in range(num_hands)]
        interrupted = False
        try:
            for task in tqdm.as_completed(tasks, total=num_hands, desc="Collecting hands"):
                await task
        except (KeyboardInterrupt, asyncio.CancelledError):
            interrupted = True
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        except Exception:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._print_stats(final=True)
            raise

        self._print_stats(final=True)
        if not interrupted:
            logger.info(f"Raw hands  → {self._hands_file}")
            logger.info(f"GTO examples → {self._examples_file}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


async def main(
    key: str,
    num_hands: int = _DEFAULT_NUM_HANDS,
    num_concurrent_hands: int = _DEFAULT_NUM_CONCURRENT_HANDS,
    output_dir: str = _DEFAULT_OUTPUT_DIR,
    inter_hand_delay: float = _DEFAULT_INTER_HAND_DELAY,
    url: str = _DEFAULT_API_URL,
    game: str = _DEFAULT_GAME_NAME,
) -> None:
    """Collect GTO Wizard training data by playing hands with a coverage agent.

    Args:
        key: Researcher API key
        num_hands: Total hands to collect (default 50 000)
        num_concurrent_hands: Parallel hands (max 20; default 5)
        output_dir: Directory for output files (default 'data')
        inter_hand_delay: Seconds to wait between hands per slot (default 0.2)
        url: Researcher API base URL
        game: Game variant name
    """
    agent = DataCollectionAgent()
    async with DataCollectionRunner.from_config(
        agent=agent,
        api_url=url,
        key=key,
        num_concurrent_hands=num_concurrent_hands,
        game_name=game,
        output_dir=Path(output_dir),
        inter_hand_delay=inter_hand_delay,
    ) as runner:
        await runner.run(num_hands)


if __name__ == "__main__":
    Fire(lambda **kwargs: asyncio.run(main(**kwargs)))
