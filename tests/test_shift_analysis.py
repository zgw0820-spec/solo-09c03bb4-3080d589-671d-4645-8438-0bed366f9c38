"""Tests for the directed shift analysis over frozen batch histories."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app import replay as replay_mod
from app.main import app, buffer
from app.replay import MAX_HISTORY_BATCHES, ReplayBuffer


# --------------------------------------------------------------------- helpers
def shift_episode(
    buf: ReplayBuffer,
    ep: str,
    modes: list,
    reward: float = 0.1,
) -> list[dict]:
    """Feed one terminal episode whose steps carry the given mode sequence.

    A 4-mode sequence becomes exactly one full fragment; shorter sequences
    become a terminal-truncated fragment.
    """
    acks = []
    for i, mode in enumerate(modes):
        acks.append(
            buf.add_step(
                episode_id=ep,
                step_index=i,
                chiller_mode=mode,
                temp_before=26.0 - i * 0.1,
                temp_after=25.4 - i * 0.1,
                reward=reward,
                done=(i == len(modes) - 1),
            )
        )
    return acks


def seeded_four_fragments() -> ReplayBuffer:
    """Four fragments with known directed-shift content."""
    buf = ReplayBuffer(capacity=200)
    shift_episode(buf, "t1", [1, 1, 2, 2])   # matches 1 -> 2 (pair 1-2)
    shift_episode(buf, "t2", [1, 2, 2, 3])   # matches 1 -> 2 (pair 0-1)
    shift_episode(buf, "u1", [3, 3, 3, 3])   # no 1 -> 2
    shift_episode(buf, "u2", [2, 2, 3, 3])   # has 2 -> 3, no 1 -> 2
    return buf


def row_for(report: dict, batch_id: int) -> dict:
    matches = [r for r in report["batches"] if r["batch_id"] == batch_id]
    assert len(matches) == 1
    return matches[0]


# ------------------------------------------------------------- match semantics
def test_shift_matches_any_adjacent_pair_with_direction():
    buf = ReplayBuffer(capacity=100)
    shift_episode(buf, "a", [1, 1, 2, 2])
    rep = buf.shift_report(1, 2, recent_batches=10)
    # no batches yet -> empty window
    assert rep["window_size"] == 0

    buf.sample_batch(1)
    rep = buf.shift_report(1, 2)
    assert rep["batches"][0]["matching_fragments"] == 1

    # direction is ordered: 2 -> 1 is a different shift
    rep_down = buf.shift_report(2, 1)
    assert rep_down["batches"][0]["matching_fragments"] == 0

    # a fragment containing the pair at any position counts once per draw,
    # even if the pattern appears in more than one adjacent pair
    buf2 = ReplayBuffer(capacity=100)
    shift_episode(buf2, "b", [1, 2, 1, 2])  # 1->2 at pairs 0 and 2
    buf2.sample_batch(5)
    row = buf2.shift_report(1, 2)["batches"][0]
    assert row["matching_fragments"] == 1
    assert row["actual_hits"] == 5  # every one of the 5 repeats is the same frag


def test_mode_label_and_numeric_string_coercion():
    buf = ReplayBuffer(capacity=100)
    shift_episode(buf, "lab", ["1档", "1档", "2档", "2档"])
    buf.sample_batch(3)
    # label-to-label exact
    assert buf.shift_report("1档", "2档")["batches"][0]["actual_hits"] == 3
    # a plain numeric query must not silently match a decorated label
    assert buf.shift_report("1", "2")["batches"][0]["matching_fragments"] == 0

    # Numeric gears (the page's shift builder sends JSON numbers): query
    # params arrive as strings and are normalized to the same numeric key.
    num = ReplayBuffer(capacity=100)
    shift_episode(num, "num", [1, 1, 2, 2])
    num.sample_batch(3)
    assert num.shift_report("1", "2")["batches"][0]["matching_fragments"] == 1
    assert num.shift_report(1, 2)["batches"][0]["actual_hits"] == 3
    # numeric text with decimals canonicalizes against integral stored modes
    assert num.shift_report("1.0", "2.0")["batches"][0]["matching_fragments"] == 1


# ------------------------------------------------------------- expectations
def test_expectations_use_full_population_and_draw_counts():
    buf = seeded_four_fragments()
    # Deterministic cyclic draws: fragment ids 1,2,3,4 in draw order.
    def fake_choices(population, weights=None, k=1):
        return [population[i % len(population)] for i in range(k)]

    original = replay_mod.random.choices
    replay_mod.random.choices = fake_choices  # type: ignore[assignment]
    try:
        batch = buf.sample_batch(4)
    finally:
        replay_mod.random.choices = original

    assert batch["batch_id"] == 1
    row = row_for(buf.shift_report(1, 2, recent_batches=10), 1)
    assert row["pool_size"] == 4
    assert row["matching_fragments"] == 2
    assert row["actual_hits"] == 2  # draws were f1 (match), f2 (match), f3, f4
    assert row["hit_draw_positions"] == [1, 2]
    # equal weight: batch_size * k / N = 4 * 2 / 4 = 2
    assert row["expected_equal"] == pytest.approx(2.0)
    # all weights start at 1.0 -> weighted expectation equals equal here
    assert row["expected_weighted"] == pytest.approx(2.0)
    summary = buf.shift_report(1, 2)["summary"]
    assert summary["actual_hits"] == 2
    assert summary["expected_equal_hits"] == pytest.approx(2.0)


def test_weighted_expectation_differs_from_equal_after_reweight():
    buf = seeded_four_fragments()
    # Give the two non-matching fragments high weights; matching stay at 1.
    buf._fragments[3].weight = 5.0
    buf._fragments[4].weight = 5.0
    buf.sample_batch(12)
    row = row_for(buf.shift_report(1, 2), 1)
    assert row["total_weight"] == pytest.approx(12.0)
    assert row["matching_weight"] == pytest.approx(2.0)
    # weighted: 12 * 2/12 = 2 ; equal: 12 * 2/4 = 6
    assert row["expected_weighted"] == pytest.approx(2.0)
    assert row["expected_equal"] == pytest.approx(6.0)
    assert row["match_weight_ratio"] == pytest.approx(1 / 6)
    assert row["match_fragment_ratio"] == pytest.approx(0.5)


def test_repeated_same_fragment_counts_per_occurrence():
    buf = ReplayBuffer(capacity=100)
    shift_episode(buf, "only", [2, 2, 3, 3])  # matches 2 -> 3
    buf.sample_batch(20)
    row = buf.shift_report(2, 3)["batches"][0]
    assert row["actual_hits"] == 20
    assert row["hit_draw_positions"] == list(range(1, 21))
    assert row["expected_weighted"] == pytest.approx(20.0)
    assert row["expected_equal"] == pytest.approx(20.0)


# ------------------------------------------------- frozen snapshots over time
def test_old_batch_keeps_draw_time_weights_after_reweight_and_eviction():
    buf = seeded_four_fragments()
    # seeded_four_fragments uses capacity 200; shrink via a dedicated small
    # buffer so the 16 initial steps fit at draw time but later aging steps
    # force the original fragments out through FIFO eviction.
    buf = ReplayBuffer(capacity=40)
    shift_episode(buf, "t1", [1, 1, 2, 2])   # fragment 1
    shift_episode(buf, "t2", [1, 2, 2, 3])   # fragment 2
    shift_episode(buf, "u1", [3, 3, 3, 3])   # fragment 3
    shift_episode(buf, "u2", [2, 2, 3, 3])   # fragment 4
    assert buf.snapshot()["buffered_steps"] == 16
    buf.sample_batch(8)  # batch 1, all weights 1.0
    before = buf.shift_report(1, 2, recent_batches=10)
    row_before = row_for(before, 1)
    assert row_before["expected_weighted"] == pytest.approx(4.0)  # 8 * 2/4

    # TD write-back changes a still-pool fragment's weight ...
    applied = buf.report_error(3, td_error=98.99, update_step=1)
    assert applied["applied"] is True
    assert buf._fragments[3].weight == pytest.approx(99.0)

    # ... and FIFO eviction removes the old fragments from the live pool.
    for i in range(120):
        buf.add_step(
            episode_id="aging",
            step_index=i,
            chiller_mode=9,
            temp_before=30.0,
            temp_after=29.0,
            reward=0.0,
            done=(i == 119),
        )
    assert buf.fragment_detail(1) is None
    assert buf.fragment_detail(4) is None
    assert buf.snapshot()["stats"]["fragments_evicted"] >= 4

    after = buf.shift_report(1, 2, recent_batches=10)
    row_after = row_for(after, 1)
    # The old batch is still checked against the frozen population/weights.
    assert row_after["pool_size"] == 4
    assert row_after["matching_fragments"] == 2
    assert row_after["total_weight"] == pytest.approx(4.0)
    assert row_after["matching_weight"] == pytest.approx(2.0)
    assert row_after["expected_weighted"] == pytest.approx(4.0)
    assert row_after["expected_equal"] == pytest.approx(4.0)
    assert row_after["actual_hits"] == row_before["actual_hits"]
    assert after["history_size"] == 1


def test_history_keeps_newest_100_sample_batches_only():
    buf = ReplayBuffer(capacity=100)
    assert buf.sample_batch(1) is None  # nothing drawable -> not a batch record
    shift_episode(buf, "e", [1, 2, 2, 1])
    for _ in range(MAX_HISTORY_BATCHES + 5):
        assert buf.sample_batch(1) is not None
    snap = buf.snapshot()
    assert snap["batch_history_size"] == MAX_HISTORY_BATCHES
    assert snap["stats"]["batch_history_evicted"] == 5

    rep = buf.shift_report(1, 2, recent_batches=100)
    assert rep["window_size"] == 100
    assert [r["batch_id"] for r in rep["batches"]][0] == 6  # ids 6..105
    assert [r["batch_id"] for r in rep["batches"]][-1] == 105

    # recent_batches tails the window
    tail = buf.shift_report(1, 2, recent_batches=3)
    assert [r["batch_id"] for r in tail["batches"]] == [103, 104, 105]


def test_reset_starts_empty_window_and_restarts_batch_ids():
    buf = seeded_four_fragments()
    buf.sample_batch(2)
    assert buf.shift_report(1, 2)["history_size"] == 1
    buf.reset()
    assert buf.snapshot()["batch_history_size"] == 0
    rep = buf.shift_report(1, 2)
    assert rep["history_size"] == 0 and rep["window_size"] == 0
    assert rep["message"]
    shift_episode(buf, "new", [1, 1, 2, 2])
    buf.sample_batch(1)
    row = buf.shift_report(1, 2)["batches"][0]
    assert row["batch_id"] == 1


def test_recent_batches_validation():
    buf = seeded_four_fragments()
    with pytest.raises(ValueError):
        buf.shift_report(1, 2, recent_batches=0)
    with pytest.raises(ValueError):
        buf.shift_report(1, 2, recent_batches=101)
    with pytest.raises(ValueError):
        buf.shift_report(1, 2, recent_batches="10")  # type: ignore[arg-type]


# ------------------------------------------------------------- concurrency
def test_concurrent_draws_and_queries_never_see_half_batches():
    buf = seeded_four_fragments()
    errors: list[BaseException] = []

    def drawer():
        try:
            for _ in range(60):
                batch = buf.sample_batch(5)
                assert batch is not None
                assert "batch_id" in batch
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def querier():
        try:
            for _ in range(60):
                rep = buf.shift_report(1, 2, recent_batches=20)
                assert rep["window_size"] <= 20
                for row in rep["batches"]:
                    assert set(
                        {
                            "batch_id",
                            "batch_size",
                            "pool_size",
                            "actual_hits",
                            "expected_weighted",
                            "expected_equal",
                        }
                    ).issubset(row.keys())
                    assert 0 <= row["actual_hits"] <= row["batch_size"]
                    assert row["expected_equal"] >= 0
                    assert row["expected_weighted"] >= 0
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=drawer) for _ in range(4)]
    threads += [threading.Thread(target=querier) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert buf.snapshot()["batch_history_size"] == MAX_HISTORY_BATCHES


# ---------------------------------------------------------------------- API
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_global_buffer():
    buffer.reset()
    yield
    buffer.reset()


def _api_shift_episode(ep: str, modes: list) -> None:
    steps = [
        {
            "episode_id": ep,
            "step_index": i,
            "chiller_mode": mode,
            "temp_before": 26.0 - i * 0.1,
            "temp_after": 25.4 - i * 0.1,
            "reward": 0.1,
            "done": i == len(modes) - 1,
        }
        for i, mode in enumerate(modes)
    ]
    r = client.post("/api/steps/batch", json=steps)
    assert r.status_code == 200, r.text


def test_api_shift_query_post_and_get():
    _api_shift_episode("a", [1, 1, 2, 2])
    _api_shift_episode("b", [3, 3, 3, 3])
    d = client.post("/api/samples", json={"batch_size": 6}).json()
    assert d["batch_id"] == 1

    post = client.post(
        "/api/shift-query",
        json={"from_mode": 1, "to_mode": 2, "recent_batches": 10},
    )
    assert post.status_code == 200
    body = post.json()
    assert body["history_size"] == 1 and body["window_size"] == 1
    row = body["batches"][0]
    assert row["pool_size"] == 2
    assert row["matching_fragments"] == 1
    # deterministic only statistically; with 6 draws from 2 equal-weight frags
    assert 0 <= row["actual_hits"] <= 6
    assert row["expected_equal"] == pytest.approx(3.0)
    assert row["expected_weighted"] == pytest.approx(3.0)
    assert body["summary"]["expected_equal_hits"] == pytest.approx(3.0)
    assert body["summary"]["expected_weighted_hits"] == pytest.approx(3.0)
    assert "elapsed_ms" in body

    get = client.get(
        "/api/shift-analysis",
        params={"from_mode": "1", "to_mode": "2", "recent_batches": "10"},
    )
    assert get.status_code == 200
    assert get.json()["batches"][0]["batch_id"] == 1


def test_api_shift_query_validation_and_empty():
    r = client.post(
        "/api/shift-query", json={"from_mode": 1, "to_mode": 2, "recent_batches": 0}
    )
    assert r.status_code == 422
    r = client.post(
        "/api/shift-query", json={"from_mode": 1, "to_mode": 2, "recent_batches": 101}
    )
    assert r.status_code == 422
    r = client.get("/api/shift-analysis", params={"from_mode": 1})
    assert r.status_code == 422
    r = client.post("/api/shift-query", json={"from_mode": 1, "to_mode": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["window_size"] == 0 and body["batches"] == []
    assert "先" in body["message"]


def test_api_shift_report_frozen_across_reweight_and_reset():
    _api_shift_episode("target", [1, 1, 2, 2])
    _api_shift_episode("other", [3, 3, 3, 3])
    batch = client.post("/api/samples", json={"batch_size": 4}).json()
    target_id = batch["samples"][0]["fragment_id"]
    # identify the non-target fragment from state
    frags = client.get("/api/state", params={"fragment_limit": 50}).json()["fragments"]
    other_id = next(f["fragment_id"] for f in frags if f["episode_id"] == "other")

    first = client.post(
        "/api/shift-query", json={"from_mode": 1, "to_mode": 2}
    ).json()["batches"][0]
    assert first["expected_weighted"] == pytest.approx(2.0)  # 4 * 1/2

    rw = client.post(
        "/api/td-errors",
        json={"fragment_id": other_id, "td_error": 9.99, "update_step": 1},
    )
    assert rw.json()["applied"] is True and rw.json()["new_weight"] == pytest.approx(
        10.0
    )

    second = client.post(
        "/api/shift-query", json={"from_mode": 1, "to_mode": 2}
    ).json()["batches"][0]
    # old batch still valued at the original equal weights
    assert second["total_weight"] == pytest.approx(2.0)
    assert second["expected_weighted"] == pytest.approx(2.0)
    assert second["expected_equal"] == pytest.approx(2.0)

    client.post("/api/reset")
    empty = client.post("/api/shift-query", json={"from_mode": 1, "to_mode": 2}).json()
    assert empty["history_size"] == 0
    _api_shift_episode("fresh", [1, 2, 2, 2])
    new_batch = client.post("/api/samples", json={"batch_size": 1}).json()
    assert new_batch["batch_id"] == 1
    report = client.post(
        "/api/shift-query", json={"from_mode": 1, "to_mode": 2}
    ).json()
    assert report["history_size"] == 1
    assert report["batches"][0]["batch_id"] == 1
    assert target_id  # placeholder to keep id used in this scenario


def test_index_page_contains_shift_query_ui():
    html = client.get("/").text
    assert "换档核查" in html
    assert 'id="shift-from"' in html
    assert 'id="shift-to"' in html
    assert 'id="shift-recent"' in html
    assert 'id="btn-shift-query"' in html
    assert "最近批数" in html
    assert "载入换档演示数据" in html
