"""Replay buffer and sampling logic for cooling-station shift changes.

The collector reports each step of a cooling-station episode:

    episode_id, step_index, chiller_mode,
    temp_before, temp_after, reward, done

Episodes may interleave freely.  Fragments are built independently per
episode, from the earliest step that has not yet been committed:

* four consecutive steps of the same episode -> one fragment;
* if the terminal step (`done=true`) arrives before four steps are gathered,
  the fragment stops at the terminal step (length 1..3);
* steps of different episodes are never mixed.

Each fragment gets a unique id and starts with weight 1.0.  Capacity is
counted in raw steps; when full, the oldest steps are evicted in arrival
order, and any fragment that loses a step disappears from the pool.
"""

from __future__ import annotations

import itertools
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

FRAGMENT_LEN = 4
INITIAL_WEIGHT = 1.0
ERROR_WEIGHT_BASE = 0.01

#: 回放页的换档核查窗口最多保留多少个“有样本的批次”。
MAX_HISTORY_BATCHES = 100


def mode_key(value: Any) -> tuple[str, Any]:
    """Canonical key for a chiller mode.

    Gear levels may arrive as numbers (``2``) or labels (``"2档"``); numeric
    strings like ``"2"`` are treated as the same gear as ``2`` so the replay
    page's text inputs and the collector's typed payloads agree.
    """
    if isinstance(value, bool):
        return ("number", float(value))
    if isinstance(value, (int, float)):
        return ("number", float(value))
    if isinstance(value, str):
        text = value.strip()
        try:
            number = float(text)
        except ValueError:
            return ("string", text)
        if math.isfinite(number):
            return ("number", number)
        return ("string", text)
    return ("value", str(value))


@dataclass
class Step:
    episode_id: str
    step_index: int
    chiller_mode: Any
    temp_before: float
    temp_after: float
    reward: float
    done: bool
    arrival_seq: int
    fragment_id: int | None = None

    def as_trajectory_item(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "chiller_mode": self.chiller_mode,
            "temp_before": self.temp_before,
            "temp_after": self.temp_after,
            "reward": self.reward,
            "done": self.done,
        }


@dataclass
class Fragment:
    fragment_id: int
    episode_id: str
    start_step: int
    steps: list[Step]
    weight: float = INITIAL_WEIGHT
    weight_updated_at: int | None = None

    def trajectory(self) -> list[dict[str, Any]]:
        return [s.as_trajectory_item() for s in self.steps]


@dataclass
class EpisodeState:
    episode_id: str
    pending: list[Step] = field(default_factory=list)
    finished: bool = False
    next_index: int | None = None


class EpisodeSequenceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PopEntry:
    """Frozen description of one drawable fragment at batch time.

    ``modes`` is the fragment's per-step ``chiller_mode`` sequence in arrival
    order; shift matching only needs adjacent pairs of this sequence.
    """

    fragment_id: int
    weight: float
    modes: tuple[Any, ...]

    def matches_shift(self, key_from: tuple[str, Any], key_to: tuple[str, Any]) -> bool:
        """True if any adjacent step pair is exactly the directed shift."""
        for i in range(len(self.modes) - 1):
            if (
                mode_key(self.modes[i]) == key_from
                and mode_key(self.modes[i + 1]) == key_to
            ):
                return True
        return False


@dataclass(frozen=True, slots=True)
class BatchRecord:
    """Immutable, point-in-time record of one drawn batch.

    The full eligible population (ids, weights and mode sequences) is frozen
    here, so later TD write-backs or FIFO evictions cannot change how the batch
    is checked against a shift direction.  ``draw_ids`` keeps every sampled
    occurrence in draw order (repeats included).
    """

    batch_id: int
    created_at: float
    batch_size: int
    pool_size: int
    total_weight: float
    population: tuple[PopEntry, ...]
    draw_ids: tuple[int, ...]


class ReplayBuffer:
    """Thread-safe FIFO replay buffer with weighted fragment sampling."""

    MAX_CAPACITY = 100_000

    def __init__(self, capacity: int = 100_000) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("capacity must be an integer")
        if not 1 <= capacity <= self.MAX_CAPACITY:
            raise ValueError(
                f"capacity must be between 1 and {self.MAX_CAPACITY}, got {capacity}"
            )
        self.capacity = capacity
        self._lock = threading.RLock()
        self._step_seq = itertools.count(1)
        self._fragment_seq = itertools.count(1)
        self._records: deque[Step] = deque()  # every in-pool step, by arrival
        self._episodes: dict[str, EpisodeState] = {}
        self._fragments: dict[int, Fragment] = {}
        self._fragment_count_by_episode: dict[str, int] = {}
        self._next_frag_id = 1
        # Frozen per-batch snapshots for the shift-analysis window.  Only
        # batches that actually produced samples are appended; the deque is
        # trimmed to the newest MAX_HISTORY_BATCHES of them.
        self._batch_history: deque[BatchRecord] = deque()
        self._next_batch_id = 1
        self._stats: dict[str, int] = {
            "steps_received": 0,
            "steps_evicted": 0,
            "fragments_created": 0,
            "fragments_evicted": 0,
            "batches_drawn": 0,
            "fragments_sampled": 0,
            "errors_reported": 0,
            "weights_updated": 0,
            "errors_skipped": 0,
            "batch_history_evicted": 0,
            "shift_queries": 0,
        }

    # ------------------------------------------------------------------ ingest
    def add_step(
        self,
        episode_id: str,
        step_index: int,
        chiller_mode: Any,
        temp_before: float,
        temp_after: float,
        reward: float,
        done: bool = False,
    ) -> dict[str, Any]:
        """Accept one collector step and return a per-step acknowledgment."""
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a non-empty string")
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise ValueError("step_index must be an integer")
        if step_index < 0:
            raise ValueError("step_index must be >= 0")

        with self._lock:
            state = self._episodes.get(episode_id)
            if state is not None and state.finished:
                raise EpisodeSequenceError(
                    f"episode {episode_id!r} is already finished"
                )
            if state is None:
                state = EpisodeState(episode_id=episode_id)
                self._episodes[episode_id] = state
            elif state.next_index is not None and step_index != state.next_index:
                raise EpisodeSequenceError(
                    f"episode {episode_id!r}: expected step_index "
                    f"{state.next_index}, got {step_index}"
                )

            step = Step(
                episode_id=episode_id,
                step_index=step_index,
                chiller_mode=chiller_mode,
                temp_before=float(temp_before),
                temp_after=float(temp_after),
                reward=float(reward),
                done=bool(done),
                arrival_seq=next(self._step_seq),
            )
            state.pending.append(step)
            state.next_index = step_index + 1
            self._records.append(step)
            self._stats["steps_received"] += 1

            # Following the spec, eviction is by insertion order and happens
            # before fragment building, so no evicted step slips into a new
            # fragment.
            evicted = self._enforce_capacity()

            created: list[dict[str, Any]]
            if done:
                state.finished = True
                created = self._flush_terminal(state)
            else:
                created = self._commit_full_chunks(state)

            return {
                "accepted": True,
                "episode_id": episode_id,
                "step_index": step_index,
                "fragments_created": created,
                "evicted_steps": evicted,
                "buffered_steps": len(self._records),
                "capacity": self.capacity,
            }

    # --------------------------------------------------------------- internals
    def _enforce_capacity(self) -> int:
        evicted = 0
        while len(self._records) > self.capacity:
            old = self._records.popleft()
            self._evict_step(old)
            evicted += 1
        return evicted

    def _evict_step(self, step: Step) -> None:
        self._stats["steps_evicted"] += 1
        if step.fragment_id is not None and step.fragment_id in self._fragments:
            # A fragment is atomic: losing any step makes it unusable, so the
            # whole fragment leaves the pool (its other steps age out normally).
            self._remove_fragment(step.fragment_id)
        state = self._episodes.get(step.episode_id)
        if state is not None:
            state.pending = [s for s in state.pending if s is not step]
        self._maybe_forget_episode(step.episode_id)

    def _remove_fragment(self, fragment_id: int) -> None:
        fragment = self._fragments.pop(fragment_id, None)
        if fragment is None:
            return
        self._stats["fragments_evicted"] += 1
        remaining = self._fragment_count_by_episode.get(fragment.episode_id, 0) - 1
        if remaining > 0:
            self._fragment_count_by_episode[fragment.episode_id] = remaining
        else:
            self._fragment_count_by_episode.pop(fragment.episode_id, None)
        for step in fragment.steps:
            if step.fragment_id == fragment_id:
                step.fragment_id = None
        self._maybe_forget_episode(fragment.episode_id)

    def _maybe_forget_episode(self, episode_id: str) -> None:
        """Drop per-episode bookkeeping that no longer protects any data.

        Keeping it would leak memory for abandoned/interleaved episodes once
        all their steps have been evicted.  The only loss is duplicate /
        out-of-order detection for data that is no longer buffered anyway.
        """
        state = self._episodes.get(episode_id)
        if (
            state is not None
            and not state.pending
            and self._fragment_count_by_episode.get(episode_id, 0) == 0
        ):
            del self._episodes[episode_id]

    def _commit_fragment(self, state: EpisodeState, count: int) -> dict[str, Any]:
        steps = [state.pending.pop(0) for _ in range(count)]
        fragment = Fragment(
            fragment_id=self._next_frag_id,
            episode_id=state.episode_id,
            start_step=steps[0].step_index,
            steps=steps,
        )
        self._next_frag_id += 1
        for step in steps:
            step.fragment_id = fragment.fragment_id
        self._fragments[fragment.fragment_id] = fragment
        self._fragment_count_by_episode[state.episode_id] = (
            self._fragment_count_by_episode.get(state.episode_id, 0) + 1
        )
        self._stats["fragments_created"] += 1
        return {
            "fragment_id": fragment.fragment_id,
            "episode_id": fragment.episode_id,
            "start_step": fragment.start_step,
            "length": len(fragment.steps),
            "full": len(fragment.steps) == FRAGMENT_LEN,
        }

    def _commit_full_chunks(self, state: EpisodeState) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        while len(state.pending) >= FRAGMENT_LEN:
            created.append(self._commit_fragment(state, FRAGMENT_LEN))
        return created

    def _flush_terminal(self, state: EpisodeState) -> list[dict[str, Any]]:
        created = self._commit_full_chunks(state)
        if state.pending:  # 1..3 steps: short fragment ending at terminal
            created.append(self._commit_fragment(state, len(state.pending)))
        return created

    # ------------------------------------------------------------------ sample
    def sample_batch(self, batch_size: int) -> dict[str, Any] | None:
        """Draw ``batch_size`` fragments with replacement, weighted by weight.

        Eligibility, weights and probabilities are all read from one locked
        snapshot.  Returns None when nothing can be drawn.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        with self._lock:
            eligible = [f for f in self._fragments.values() if f.weight > 0]
            if not eligible:
                return None
            total = sum(f.weight for f in eligible)
            chosen = random.choices(
                eligible, weights=[f.weight for f in eligible], k=batch_size
            )
            # probability of being picked in a *single* draw
            probabilities = [f.weight / total for f in chosen]
            self._stats["batches_drawn"] += 1
            self._stats["fragments_sampled"] += batch_size
            record = self._record_batch(batch_size, eligible, total, chosen)
            return {
                "batch_id": record.batch_id,
                "batch_size": batch_size,
                "pool_size": len(eligible),
                "total_weight": total,
                "history_size": len(self._batch_history),
                "samples": [
                    {
                        "fragment_id": f.fragment_id,
                        "episode_id": f.episode_id,
                        "start_step": f.start_step,
                        "length": len(f.steps),
                        "weight": f.weight,
                        "probability": p,
                        "trajectory": f.trajectory(),
                    }
                    for f, p in zip(chosen, probabilities)
                ],
            }

    def _record_batch(
        self,
        batch_size: int,
        eligible: list[Fragment],
        total_weight: float,
        chosen: list[Fragment],
    ) -> BatchRecord:
        """Freeze the draw-time population and append one complete batch.

        Must be called while holding ``self._lock``.  The record is fully
        built before it enters the history deque, so a concurrent query can
        only ever observe complete batches.
        """
        population = tuple(
            PopEntry(
                fragment_id=f.fragment_id,
                weight=f.weight,
                modes=tuple(step.chiller_mode for step in f.steps),
            )
            for f in eligible
        )
        record = BatchRecord(
            batch_id=self._next_batch_id,
            created_at=time.time(),
            batch_size=batch_size,
            pool_size=len(eligible),
            total_weight=total_weight,
            population=population,
            draw_ids=tuple(f.fragment_id for f in chosen),
        )
        self._next_batch_id += 1
        self._batch_history.append(record)
        while len(self._batch_history) > MAX_HISTORY_BATCHES:
            self._batch_history.popleft()
            self._stats["batch_history_evicted"] += 1
        return record

    # ------------------------------------------------------------- shift check
    def shift_report(
        self, from_mode: Any, to_mode: Any, recent_batches: int = 10
    ) -> dict[str, Any]:
        """Compare observed shift hits with both expectations batch by batch.

        For every one of the most recent ``recent_batches`` *recorded* batches
        the frozen draw-time population is re-checked:

        * ``actual_hits``        - sampled occurrences whose fragment contains
                                   an adjacent ``from_mode -> to_mode`` pair
                                   (a repeated fragment counts each time);
        * ``expected_weighted``  - batch_size * (matching weight / total weight)
                                   using that batch's frozen weights;
        * ``expected_equal``     - batch_size * (matching fragments / all
                                   drawable fragments) for equal-weight draws.

        Both expectations are computed against the whole eligible population of
        the batch, never only the samples that happened to be drawn.
        """
        if isinstance(recent_batches, bool) or not isinstance(recent_batches, int):
            raise ValueError("recent_batches must be an integer")
        if not 1 <= recent_batches <= MAX_HISTORY_BATCHES:
            raise ValueError(
                f"recent_batches must be between 1 and {MAX_HISTORY_BATCHES}, "
                f"got {recent_batches}"
            )
        key_from = mode_key(from_mode)
        key_to = mode_key(to_mode)

        with self._lock:
            history = list(self._batch_history)
            self._stats["shift_queries"] += 1

        window = history[-recent_batches:]
        rows: list[dict[str, Any]] = []
        sum_actual = 0
        sum_expected_weighted = 0.0
        sum_expected_equal = 0.0
        sum_draws = 0
        sum_population_slots = 0
        sum_matching_slots = 0
        sum_pool_weight = 0.0
        sum_matching_weight = 0.0

        for record in window:
            match_by_id: dict[int, bool] = {}
            matching_fragments = 0
            matching_weight = 0.0
            for entry in record.population:
                hit = entry.matches_shift(key_from, key_to)
                match_by_id[entry.fragment_id] = hit
                if hit:
                    matching_fragments += 1
                    matching_weight += entry.weight

            actual_hits = 0
            hit_positions: list[int] = []
            for position, fragment_id in enumerate(record.draw_ids, start=1):
                if match_by_id.get(fragment_id, False):
                    actual_hits += 1
                    hit_positions.append(position)

            population_size = len(record.population)
            total_weight = record.total_weight
            expected_weighted = (
                record.batch_size * matching_weight / total_weight
                if total_weight > 0
                else 0.0
            )
            expected_equal = (
                record.batch_size * matching_fragments / population_size
                if population_size > 0
                else 0.0
            )

            sum_actual += actual_hits
            sum_expected_weighted += expected_weighted
            sum_expected_equal += expected_equal
            sum_draws += record.batch_size
            sum_population_slots += population_size
            sum_matching_slots += matching_fragments
            sum_pool_weight += total_weight
            sum_matching_weight += matching_weight

            rows.append(
                {
                    "batch_id": record.batch_id,
                    "created_at": record.created_at,
                    "created_at_iso": datetime.fromtimestamp(record.created_at)
                    .astimezone()
                    .isoformat(timespec="seconds"),
                    "batch_size": record.batch_size,
                    "pool_size": population_size,
                    "total_weight": total_weight,
                    "matching_fragments": matching_fragments,
                    "matching_weight": matching_weight,
                    "match_fragment_ratio": (
                        matching_fragments / population_size
                        if population_size
                        else 0.0
                    ),
                    "match_weight_ratio": (
                        matching_weight / total_weight if total_weight > 0 else 0.0
                    ),
                    "actual_hits": actual_hits,
                    "hit_draw_positions": hit_positions,
                    "expected_weighted": expected_weighted,
                    "expected_equal": expected_equal,
                }
            )

        return {
            "query": {
                "from_mode": from_mode,
                "to_mode": to_mode,
                "recent_batches": recent_batches,
                "from_mode_key": list(key_from),
                "to_mode_key": list(key_to),
            },
            "history_capacity": MAX_HISTORY_BATCHES,
            "history_size": len(history),
            "window_size": len(window),
            "batches": rows,
            "summary": {
                "total_draws": sum_draws,
                "actual_hits": sum_actual,
                "expected_weighted_hits": sum_expected_weighted,
                "expected_equal_hits": sum_expected_equal,
                "actual_rate": (sum_actual / sum_draws) if sum_draws else 0.0,
                "weighted_expected_rate": (
                    sum_expected_weighted / sum_draws if sum_draws else 0.0
                ),
                "equal_expected_rate": (
                    sum_expected_equal / sum_draws if sum_draws else 0.0
                ),
                "match_fragment_share": (
                    sum_matching_slots / sum_population_slots
                    if sum_population_slots
                    else 0.0
                ),
                "match_weight_share": (
                    sum_matching_weight / sum_pool_weight
                    if sum_pool_weight > 0
                    else 0.0
                ),
            },
            "message": (
                ""
                if window
                else "还没有已完成且含样本的批次：请先在“抽批”区抽取至少一批，再查询换档对照。"
            ),
        }

    # Convenience alias for callers that prefer the "stats" naming.
    shift_stats = shift_report

    # ------------------------------------------------------------------ errors
    def report_error(
        self, fragment_id: int, td_error: float, update_step: int
    ) -> dict[str, Any]:
        """Apply the TD-error weight update if it is still valid.

        weight <- |td_error| + 0.01, only when the fragment is still in the
        pool and this is the fragment's first report or ``update_step`` is
        strictly greater than the last effective update step.  All other
        reports are skipped with an explicit reason.
        """
        with self._lock:
            self._stats["errors_reported"] += 1
            if isinstance(update_step, bool) or not isinstance(update_step, int):
                return self._skip(fragment_id, "invalid_update_step")
            if update_step < 0:
                return self._skip(fragment_id, "negative_update_step")
            fragment = self._fragments.get(fragment_id)
            if fragment is None:
                return self._skip(fragment_id, "fragment_not_in_buffer")

            first = fragment.weight_updated_at is None
            if first or update_step > fragment.weight_updated_at:
                old = fragment.weight
                fragment.weight = abs(float(td_error)) + ERROR_WEIGHT_BASE
                fragment.weight_updated_at = update_step
                self._stats["weights_updated"] += 1
                return {
                    "applied": True,
                    "fragment_id": fragment_id,
                    "old_weight": old,
                    "new_weight": fragment.weight,
                    "effective_update_step": update_step,
                    "reason": "first_report" if first else "newer_update_step",
                }
            return self._skip(
                fragment_id,
                "stale_update_step",
                last_effective_update_step=fragment.weight_updated_at,
                current_weight=fragment.weight,
            )

    def _skip(self, fragment_id: int, reason: str, **extra: Any) -> dict[str, Any]:
        self._stats["errors_skipped"] += 1
        return {
            "applied": False,
            "fragment_id": fragment_id,
            "reason": reason,
            **extra,
        }

    # ------------------------------------------------------------------- read
    def snapshot(self, fragment_limit: int = 0) -> dict[str, Any]:
        with self._lock:
            data: dict[str, Any] = {
                "capacity": self.capacity,
                "buffered_steps": len(self._records),
                "fragment_count": len(self._fragments),
                "episode_count": len(self._episodes),
                "episodes_unfinished": sum(
                    1 for s in self._episodes.values() if not s.finished
                ),
                "pending_steps": sum(len(s.pending) for s in self._episodes.values()),
                "total_fragment_weight": sum(
                    f.weight for f in self._fragments.values()
                ),
                "batch_history_size": len(self._batch_history),
                "batch_history_capacity": MAX_HISTORY_BATCHES,
                "stats": dict(self._stats),
            }
            if fragment_limit > 0:
                data["fragments"] = [
                    self._fragment_summary(f)
                    for f in sorted(
                        self._fragments.values(), key=lambda x: x.fragment_id
                    )[:fragment_limit]
                ]
            return data

    @staticmethod
    def _fragment_summary(fragment: Fragment) -> dict[str, Any]:
        return {
            "fragment_id": fragment.fragment_id,
            "episode_id": fragment.episode_id,
            "start_step": fragment.start_step,
            "length": len(fragment.steps),
            "weight": fragment.weight,
            "weight_updated_at": fragment.weight_updated_at,
        }

    def fragment_detail(self, fragment_id: int) -> dict[str, Any] | None:
        with self._lock:
            fragment = self._fragments.get(fragment_id)
            if fragment is None:
                return None
            return {
                **self._fragment_summary(fragment),
                "trajectory": fragment.trajectory(),
            }

    def reset(self) -> None:
        """Empty the pool (demo/testing helper).

        Fragment ids stay monotonic across resets: a trainer holding an id
        from before the reset must never have its report aliased onto a new
        fragment that reuses the id.

        The shift-analysis window is part of the pool view: clearing the pool
        also drops every frozen batch record and restarts batch numbering, so
        the next query starts from an empty window.
        """
        with self._lock:
            self._records.clear()
            self._episodes.clear()
            self._fragments.clear()
            self._fragment_count_by_episode.clear()
            self._batch_history.clear()
            self._next_batch_id = 1
