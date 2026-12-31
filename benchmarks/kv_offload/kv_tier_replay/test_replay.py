# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""python -m pytest benchmarks/kv_offload/kv_tier_replay"""

import gzip
import itertools
import json
import random

import pytest
from replay import (
    ARMS,
    CPU,
    GPU,
    AgeBands,
    Arm,
    Model,
    Router,
    Storage,
    Turn,
    _with_pauses,
    clock,
    mean_parked,
    replay,
    stretches,
    tracelab,
)


def random_turns(seed, sessions=40, duration=10.0):
    """Sessions with random pauses that share the first two chunks."""
    rng, turns, fresh = random.Random(seed), [], iter(range(100, 10**9))
    for session in range(sessions):
        start, prompts, times = rng.uniform(0, 600), [[0, 1]], []
        for _ in range(rng.randint(1, 8)):
            new = [next(fresh) for _ in range(rng.randint(1, 6))]
            prompts.append(prompts[-1] + new)
            times.append((start, start + rng.uniform(0, duration)))
            start = times[-1][1] + rng.choice([0.1, 5, 90, 400])
        for i, (start, end) in enumerate(times):
            chunks, last = prompts[i + 1], i + 1 == len(times)
            reused, kept = len(prompts[i]) if i else 0, 0 if last else len(chunks)
            returns, tool = None if last else times[i + 1][0], rng.random() < 0.7
            size = len(chunks) + 1
            turns.append(
                Turn(start, end, size, chunks, session, reused, kept, returns, tool)
            )
    return sorted(turns, key=lambda turn: turn.start)


@pytest.mark.parametrize("name", ARMS)
def test_model_repeats_vllm(name):
    engine = pytest.importorskip("engine")
    outcomes = []
    for backend in (engine.Engine, Model):
        storage = Storage(capacity=600, hot_s=300, renew_s=60)
        counts = replay(random_turns(1), ARMS[name], backend(150, storage), storage, 30)
        outcomes.append((*counts, storage, storage.deleted, storage.count))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0]["storage"] > 0


@pytest.mark.parametrize("name", ["LRU", "lease on every turn, 10 min"])
def test_model_repeats_vllm_without_storage(name):
    engine = pytest.importorskip("engine")
    counts = []
    for backend in (engine.Engine, Model):
        storage = Storage(capacity=0)
        run = replay(random_turns(1), ARMS[name], backend(150, storage), storage, 30)
        counts.append(run[0])
        assert not storage
    assert counts[0] == counts[1]
    assert counts[0]["back lost"] > 0 and not counts[0]["storage"]


def test_lease_on_every_turn_is_lru_if_turns_take_no_time():
    """With a lease on everything, leased chunks evict each other in LRU order."""
    counts = []
    for arm in (Arm(), Arm(lease_s=3600)):
        storage = Storage()
        turns = random_turns(2, duration=0.0)
        counts.append(replay(turns, arm, Model(150, storage), storage, 30)[0])
    assert counts[0] == counts[1]


def test_running_turn_has_no_lease():
    """The lease comes at the end of a turn, so its new chunks go first until then."""
    storage = Storage()
    tier = Model(4, storage)
    clock.now = 0.0
    leased, running = [10, 11, 12], [20]
    tier.start("a", Turn(0, 0, 4, leased, session=1), 0, 3, lease_s=60)
    tier.finish("a")
    tier.start("b", Turn(1, 9, 2, running, session=2), 0, 1, lease_s=60)
    tier.start("c", Turn(2, 9, 2, [30], session=3), 0, 1, lease_s=60)
    assert 20 not in tier and all(chunk in tier for chunk in leased)


def test_evictor_skips_hot_files_and_stops_at_70_percent():
    storage = Storage(capacity=100, hot_s=3600)
    clock.now = 0.0
    for chunk in range(80):
        storage.store(chunk)
    clock.now = 3000.0
    for chunk in range(80, 95):
        storage.store(chunk)
    storage.evict(on_cpu=lambda chunk: False)
    assert len(storage) == 95  # nothing is older than an hour
    clock.now = 3600.0
    storage.evict(on_cpu=lambda chunk: chunk < 10)
    assert len(storage) == 70 and all(chunk in storage for chunk in range(80, 95))
    was_on_cpu = sum(chunk < 10 for chunk in storage.deleted)
    assert storage.count["deleted, copy on CPU"] == was_on_cpu


@pytest.mark.parametrize(
    ("share", "swap", "good"),
    [(1.0, False, True), (0.1, False, False), (0.1, True, True)],
)
def test_age_bands_delete_the_old_half_first(share, swap, good):
    """A small queue fills up with young files unless it swaps them for older ones."""
    ages = {file: 60.0 * file for file in range(200)}
    queue = AgeBands([60 * 100], share, swap)
    deleted = list(itertools.islice(queue.victims(ages, len(ages)), 60))
    assert len(set(deleted)) == 60 and len(queue.queued) <= share * 200
    assert all(file >= 100 for file in deleted) == good


def test_stamp_is_renewed_at_most_once_per_interval():
    storage = Storage(renew_s=60, renew_on=(CPU,))
    clock.now = 0.0
    storage.store(1)
    for clock.now in (30.0, 59.0, 60.0, 61.0):
        storage.touch(1)
    assert storage[1] == 60.0 and storage.count["renewed"] == 1
    clock.now = 200.0
    storage.used([1, 2], GPU)
    assert storage[1] == 60.0
    storage.used([1, 2], CPU)
    assert storage[1] == 200.0


def test_mean_parked_counts_only_kv_that_comes_back():
    turns = [
        Turn(0, 10, 3, [1, 2], session=1, kept=2, returns=60.0),
        Turn(20, 30, 5, [1, 9, 8, 7], session=2, kept=1, returns=50.0),  # shares 1
        Turn(60, 70, 4, [1, 2, 3], session=1, reused=2),
    ]
    assert mean_parked(turns, 0, 100) == pytest.approx(2 * 50 / 100)


def test_fill_gate_with_hysteresis():
    router = Router(ARMS["drop over 90%, stop under 80%"], tier_chunks=10)
    states = []
    for fill in (0.85, 0.91, 0.85, 0.80, 0.85):
        router.scrape(fill, 0.0, 0)
        states.append(router.full)
    assert states == [False, True, True, False, False]


def test_pauses_move_the_later_rounds():
    """Rounds that overlap keep their overlap; the rest of the session moves."""
    rounds = [
        (0.0, 10.0, 5000, 0, True),
        (12.0, 20.0, 6000, 5000, False),  # 2 s after a tool call
        (18.0, 30.0, 7000, 6000, False),  # starts before the round above ends
        (90.0, 95.0, 8000, 7000, True),  # 60 s after an answer
    ]
    moved = _with_pauses(rounds, after_tool=10, after_answer=0.5)
    assert [start for start, *_ in moved] == [0.0, 30.0, 36.0, 78.0]
    assert [end - start for start, end, *_ in moved] == [10.0, 8.0, 12.0, 5.0]
    assert _with_pauses(rounds, 1.0, 1.0) == rounds


def test_tracelab_sessions(tmp_path):
    def row(minute, tokens, cached, tools):
        at = f"2026-06-01T10:{minute:02}"
        return {
            "user": "u", "session_id": "s", "model": "m",
            "input_tokens_total": tokens, "prefix_tokens": cached, "tools": tools,
            "timing_events": [
                {"event_type": "user_message", "timestamp": f"{at}:00.000Z"},
                {"event_type": "text", "timestamp": f"{at}:30.000Z"},
            ],
        }  # fmt: skip

    path = tmp_path / "trace.jsonl.gz"
    rows = [row(0, 5000, 0, [{}]), row(1, 9000, 10, [{}]), row(5, 3000, 1000, [])]
    with gzip.open(path, "wt") as file:
        file.writelines(json.dumps(r) + "\n" for r in rows)
    turns = stretches(tracelab(path), [1], 1.0, seed=0, chunk_tokens=1000)
    assert [len(t.chunks) for t in turns] == [5, 9, 3]
    # A longer prompt keeps the whole one before; a shorter one the cached prefix.
    assert [t.reused for t in turns] == [0, 5, 1]
    assert turns[1].chunks[:5] == turns[0].chunks
    assert turns[2].chunks[1:] != turns[1].chunks[1:3]
    assert [t.returns and t.returns - t.end for t in turns] == [30.0, 210.0, None]
    assert [t.tool for t in turns] == [True, True, False]
