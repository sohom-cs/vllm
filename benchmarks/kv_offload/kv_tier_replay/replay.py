# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay agent sessions through vLLM's CPU KV tier with a storage tier behind it.

No GPU and no model. The replay asks which copy of a session's KV is left when its next
turn arrives: the one on the GPU, in CPU memory, in storage, or none. An arm says what a
router or client does with `cpu.retain`, `cpu.release` and `cpu.invalidate`. The README
explains the arms, the traces and what is left out.

    python replay.py syfi_coding_trace.jsonl.gz --pressure 1 2 --draws 10 > out.jsonl
    python report.py out.jsonl
"""

import argparse
import bisect
import gzip
import heapq
import itertools
import json
import math
import random
import statistics
import zlib
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

GPU, CPU, STORAGE, LOST = "gpu", "cpu", "storage", "lost"
SCRAPE_S = 15.0  # a router reads the engine's metrics this often


class Clock:
    """The trace's clock, also for vLLM's leases and idle times."""

    now = 0.0

    def monotonic(self):
        return self.now


clock = Clock()


class Turn(NamedTuple):
    start: float  # the request arrives
    end: float  # its last token is out
    tokens: int  # prompt length
    chunks: list[int]  # the prompt's full chunks, equal ids for equal prefixes
    session: int | None  # None for a one-off request
    reused: int = 0  # leading chunks the session's previous turn had too
    kept: int = 0  # leading chunks its next turn asks for again
    returns: float | None = None  # when that turn arrives
    tool: bool | None = None  # ends in a tool call; None if the trace does not say


@dataclass(frozen=True)
class Arm:
    """What a router or client does with a session's KV on the CPU tier."""

    lease_s: float = 0.0  # `cpu.retain` with this TTL on a turn
    lease_on: str = "every turn"  # or "answer", "tool call": how the turn ends
    at_end: str = ""  # action for the lease when the session is over
    drop: str = ""  # `cpu.invalidate` after "every turn" or before a "long pause"
    gate: str = ""  # drop only while the tier is "full", or if it evicts "sooner",
    # or while more KV is "parked" than the tier holds
    high: float = 1.0  # "full" starts above this fill level
    low: float = 1.0  # and stops at this one


def _lease(minutes, **more):
    return Arm(lease_s=60.0 * minutes, **more)


# A drop needs a lease that names the session's chunks, so these arms lease every turn.
_every, _long = {"drop": "every turn"}, {"drop": "long pause"}
_85, _90, _90_80 = (
    {"gate": "full", "high": high, "low": low}
    for high, low in ((0.85, 0.85), (0.90, 0.90), (0.90, 0.80))
)
ARMS = {
    "LRU": Arm(),
    **{f"lease on every turn, {m} min": _lease(m) for m in (1, 5, 10, 15, 30, 60)},
    "lease after final answers only": _lease(15, lease_on="answer"),
    "lease after tool calls only": _lease(15, lease_on="tool call"),
    "release at session end": _lease(60, at_end="cpu.release"),
    "drop at session end": _lease(60, at_end="cpu.invalidate"),
    "drop after every turn": _lease(60, **_every),
    "drop while over 85% full": _lease(60, **_every, **_85),
    "drop while over 90% full": _lease(60, **_every, **_90),
    "drop over 90%, stop under 80%": _lease(60, **_every, **_90_80),
    "drop if evicted before it returns": _lease(60, **_every, gate="sooner"),
    "drop before long pauses": _lease(60, **_long),
    "drop before long pauses, over 90% full": _lease(60, **_long, **_90),
    "drop before long pauses, if evicted": _lease(60, **_long, gate="sooner"),
    "drop before long pauses, if parked KV exceeds the tier": _lease(
        60, **_long, gate="parked"
    ),
}
LONG_PAUSE_S = 60.0


# --- storage tier --------------------------------------------------------------------


class Storage(dict):
    """The files of the storage tier: chunk -> time stamp.

    Unlimited by default, and none at all with a capacity of 0. With another capacity,
    `evict` works like llm-d's PVC evictor
    (llm-d-kv-cache, kv_connectors/pvc_evictor): from 85% on it deletes files down to
    70% and skips those with a stamp younger than `hot_s`. It takes them in discovery
    order, which is by hash; `oldest_first` sorts by stamp instead, and `queue` is an
    `AgeBands`. A stamp is renewed when the chunk is read from storage or offered for a
    store again, but not before it is `renew_s` old. `renew_on` can add the turns that
    find it on the CPU tier or GPU.
    """

    def __init__(
        self,
        capacity=math.inf,
        hot_s=3600.0,
        renew_s=0.0,
        renew_on=(),
        oldest_first=False,
        queue=None,
    ):
        super().__init__()
        self.capacity, self.hot_s, self.renew_s = capacity, hot_s, renew_s
        self.renew_on, self.oldest_first, self.queue = renew_on, oldest_first, queue
        self.position = 0  # of the evictor in its sweep over the directories
        self.deleted = {}  # chunk -> whether the CPU tier had it then
        self.count = Counter()

    def store(self, chunk):
        if not self.capacity:
            return
        if chunk in self:  # the fs tier does not write a file twice
            self.touch(chunk)
        else:
            self[chunk] = clock.now
            self.deleted.pop(chunk, None)
            self.count["written"] += 1

    def touch(self, chunk):
        if clock.now - self[chunk] >= self.renew_s:
            self[chunk] = clock.now
            self.count["renewed"] += 1

    def used(self, chunks, tier):
        """A turn found these chunks on another tier."""
        if tier in self.renew_on:
            for chunk in chunks:
                if chunk in self:
                    self.touch(chunk)

    def evict(self, on_cpu):
        if len(self) < 0.85 * self.capacity:
            return
        cold = [c for c, stamp in self.items() if clock.now - stamp >= self.hot_s]
        if self.queue:
            ages = {chunk: clock.now - self[chunk] for chunk in cold}
            cold = self.queue.victims(ages, len(self))
        elif self.oldest_first:
            cold.sort(key=self.__getitem__)
        else:
            cold.sort(key=lambda chunk: (_directory(chunk) - self.position) % 2**32)
        for chunk in itertools.islice(cold, len(self) - int(0.7 * self.capacity)):
            del self[chunk]
            self.deleted[chunk] = on_cpu(chunk)
            self.count["deleted"] += 1
            self.count["deleted, copy on CPU"] += self.deleted[chunk]
            self.position = _directory(chunk)


class AgeBands:
    """The deletion queue of guygir's age-band branch of the PVC evictor.

    Crawlers walk over the files and queue the cold ones. The deleter takes the oldest
    band first, and in a band the file that was found first. The queue holds `share` of
    the files. When it is full the crawlers wait. With `swap` they go on, and a file of
    an older band replaces one of the youngest. They see every file between two
    cleanups, and `scan` files for each deletion during a cleanup.
    """

    def __init__(self, borders_s=(), share=1.0, swap=False, scan=10):
        self.borders_s, self.share, self.swap, self.scan = borders_s, share, swap, scan
        self.queued = {}  # file -> None, in the order they were found
        self.position = 0  # of the crawlers in the directories

    def victims(self, ages, files):
        """Yield the files to delete. `ages` has the cold ones, `files` counts all."""
        room = max(1, int(self.share * files))
        band = {f: bisect.bisect_right(self.borders_s, age) for f, age in ages.items()}
        walk = sorted(band, key=lambda f: (_directory(f) - self.position) % 2**32)
        self.queued = {f: None for f in self.queued if f in band}
        bands = defaultdict(OrderedDict)
        for file in self.queued:
            bands[band[file]][file] = None
        steps = itertools.cycle(walk)
        waiting = None  # the file that a crawler holds while the queue is full

        def crawl(count):
            nonlocal waiting
            for _ in range(count):
                file = next(steps) if waiting is None else waiting
                waiting = None
                self.position = _directory(file)
                if file in band and file not in self.queued:
                    if len(self.queued) >= room:
                        youngest = min(b for b in bands if bands[b])
                        if not self.swap:
                            waiting = file
                            return
                        if band[file] <= youngest:
                            continue
                        del self.queued[bands[youngest].popitem()[0]]
                    self.queued[file] = bands[band[file]][file] = None

        crawl(len(walk))
        while self.queued:
            file, _ = bands[max(b for b in bands if bands[b])].popitem(last=False)
            del self.queued[file], band[file]
            yield file
            crawl(self.scan if self.queued else len(walk))


def _directory(chunk):
    """Place of a chunk's file in the tree: a hash, so unrelated to age or session."""
    return zlib.crc32(str(chunk).encode())


# --- CPU tier ------------------------------------------------------------------------


class Model:
    """vLLM's CPU tier and promotions in plain Python, for many runs.

    Same interface as `Engine` in engine.py, which drives the real managers; the tests
    check that both serve every turn from the same tiers.
    """

    def __init__(self, capacity, storage):
        self.capacity, self.storage = capacity, storage
        self.rank = {}  # resident chunk -> order of its last use
        self.uses = 0
        self.heaps = [], []  # (rank, chunk) without and with a lease, stale ones too
        self.leases = {}  # session -> (expiry, chunks)
        self.holders = Counter()  # chunk -> number of its leases
        self.loaded_at = {}  # resident chunk -> its last load to the GPU
        self.idle = []  # idle seconds of the chunks evicted since the last scrape
        self.running = {}

    def __contains__(self, chunk):
        return chunk in self.rank

    def start(self, name, turn, on_gpu, limit, lease_s):
        """Serve a prompt whose first `on_gpu` chunks are on the GPU.

        Returns the tier of each chunk found after them, up to `limit` chunks.
        """
        self._expire()
        found = []
        for chunk in turn.chunks[on_gpu:limit]:
            if chunk in self.rank:
                found.append(CPU)
            elif chunk in self.storage:
                found.append(STORAGE)
            else:
                break
        # The connector offers only what follows a load, or everything without one.
        used = turn.chunks[on_gpu:] if found else turn.chunks
        loaded, offered = used[: len(found)], used[len(found) :]
        self.uses += 1
        for chunk in self._add(loaded, 0):  # promotions
            self.storage.touch(chunk)
        self.loaded_at.update(dict.fromkeys(loaded, clock.now))
        # The load is over: these chunks have no lease yet and can make room again.
        for chunk in self._add(offered, len(loaded)):
            self.storage.store(chunk)
        self.running[name] = turn.session, used, lease_s
        return found

    def finish(self, name):
        """The answer is out: commit the recency and grant the lease."""
        self._expire()
        session, used, lease_s = self.running.pop(name)
        used = [c for c in used if c in self.rank]
        self.uses += 1
        self._touch(used)
        if lease_s:
            expiry, chunks = self.leases.pop(session, (0.0, set()))
            self._unlease([c for c in chunks if c not in self.rank])
            chunks = {c for c in chunks if c in self.rank}
            for chunk in used:
                if chunk not in chunks:
                    chunks.add(chunk)
                    self.holders[chunk] += 1
                    heapq.heappush(self.heaps[1], (self.rank[chunk], chunk))
            self.leases[session] = max(expiry, clock.now + lease_s), chunks

    def act(self, action, session):
        """Apply `cpu.release` or `cpu.invalidate`; return the chunks that leave."""
        self._expire()
        _, chunks = self.leases.pop(session, (0.0, ()))
        self._unlease(chunks)
        if action != "cpu.invalidate":
            return []
        gone = [c for c in chunks if c in self.rank and c not in self.holders]
        for chunk in gone:
            del self.rank[chunk]
            self.loaded_at.pop(chunk, None)
        return gone

    def scrape(self):
        """Fill level, and the idle seconds before eviction since the last scrape."""
        self._expire()
        idle, self.idle = self.idle, []
        return len(self.rank) / self.capacity, sum(idle), len(idle)

    def _add(self, chunks, first):
        """Make the chunks resident; return those that were not."""
        new = [c for c in chunks if c not in self.rank]
        self._evict(len(self.rank) + len(new) - self.capacity, keep=set(chunks))
        self._touch(chunks, first)
        return new

    def _touch(self, chunks, first=0):
        for i in reversed(range(len(chunks))):  # the end of a prompt is evicted first
            rank = self.rank[chunks[i]] = self.uses, -first - i
            heapq.heappush(self.heaps[chunks[i] in self.holders], (rank, chunks[i]))
        for held, heap in enumerate(self.heaps):
            if len(heap) > 4 * self.capacity:  # drop the stale entries
                live = self.rank.items()
                heap[:] = [(r, c) for c, r in live if (c in self.holders) == held]
                heapq.heapify(heap)

    def _evict(self, count, keep):
        for held, heap in enumerate(self.heaps):  # leased chunks go last
            kept = []
            while count > 0 and heap:
                rank, chunk = heapq.heappop(heap)
                if self.rank.get(chunk) != rank or (chunk in self.holders) != held:
                    continue  # stale entry
                if chunk in keep:
                    kept.append((rank, chunk))
                    continue
                del self.rank[chunk]
                count -= 1
                if chunk in self.loaded_at:
                    self.idle.append(clock.now - self.loaded_at.pop(chunk))
            for entry in kept:
                heapq.heappush(heap, entry)

    def _unlease(self, chunks):
        for chunk in chunks:
            self.holders[chunk] -= 1
            if not self.holders[chunk]:
                del self.holders[chunk]
                if chunk in self.rank:
                    heapq.heappush(self.heaps[0], (self.rank[chunk], chunk))

    def _expire(self):
        for session in [s for s, v in self.leases.items() if v[0] <= clock.now]:
            self._unlease(self.leases.pop(session)[1])


# --- the router's view and the replay ------------------------------------------------


class Router:
    """Decides about leases and drops from the last scrape and what it has routed.

    "long pause" is an oracle: it knows when the session returns. The gates are not.
    """

    def __init__(self, arm, tier_chunks):
        self.arm, self.tier_chunks = arm, tier_chunks
        self.full = False
        self.idle_s = math.inf  # mean idle time of the chunks the tier evicts
        self.pauses = defaultdict(list)
        self.waiting = {}  # session -> (end of its last turn, chunks of its prompt)

    def turn_starts(self, turn):
        if turn.session in self.waiting:
            ended, _ = self.waiting.pop(turn.session)
            self.pauses[turn.session].append(clock.now - ended)

    def turn_ends(self, turn):
        """Return whether the session's KV leaves the CPU tier now."""
        if turn.session is None:
            return False
        self.waiting[turn.session] = clock.now, len(turn.chunks)
        return self._drops(turn)

    def scrape(self, fill, idle_sum, idle_count):
        """Take in a scrape; return whether the fill gate changes."""
        was = self.full
        self.full = fill > self.arm.high or (was and fill > self.arm.low)
        self.idle_s = idle_sum / idle_count if idle_count else math.inf
        return self.full != was

    def lease_s(self, turn):
        ends_in = {True: "tool call", False: "answer", None: ""}[turn.tool]
        leased = self.arm.lease_on in ("every turn", ends_in)
        return self.arm.lease_s if leased and turn.session is not None else 0.0

    def _drops(self, turn):
        pause = turn.returns - turn.end if turn.returns is not None else math.inf
        if self.arm.drop == "long pause" and pause <= LONG_PAUSE_S:
            return False
        if self.arm.gate == "full":
            return self.full
        if self.arm.gate == "sooner":
            if self.arm.drop == "every turn":  # guess from the session's past
                past = self.pauses[turn.session]
                pause = statistics.median(past) if past else 0.0
            return pause > self.idle_s
        if self.arm.gate == "parked":  # counts a session until it is silent for 15 min
            recent = [n for at, n in self.waiting.values() if clock.now - at < 900]
            return sum(recent) > self.tier_chunks
        return bool(self.arm.drop)


def parked_chunks(turns):
    """(time, change) of the KV that waits for its session's next turn, by chunk."""
    waiting = Counter()
    events = [(t.end, 0, t.chunks[: t.kept]) for t in turns if t.returns is not None]
    events += [
        (t.returns, 1, t.chunks[: t.kept]) for t in turns if t.returns is not None
    ]
    for at, back, chunks in sorted(events, key=lambda e: e[:2]):
        before = len(waiting)
        if back:
            waiting.subtract(chunks)
            for chunk in chunks:
                if not waiting[chunk]:
                    del waiting[chunk]
        else:
            waiting.update(chunks)
        yield at, len(waiting) - before


def mean_parked(turns, since, until):
    """Time average of the parked chunks between two times."""
    level, last, area = 0, since, 0.0
    for at, change in parked_chunks(turns):
        at = min(max(at, since), until)
        area += level * (at - last)
        level, last = level + change, at
    return (area + level * (until - last)) / (until - since)


def timeline(turns):
    """Scrapes, starts and ends in order; a turn starts after all that have ended."""
    events = []
    for i, turn in enumerate(turns):
        events += [(turn.start, 2 * i + 1, "start"), (turn.end, 2 * i + 2, "end")]
    scrapes = int(max(turn.end for turn in turns) // SCRAPE_S)
    events += [(n * SCRAPE_S, 0, "scrape") for n in range(1, scrapes + 1)]
    for at, order, what in sorted(events):
        yield at, what, (order - 1) // 2


def replay(turns, arm, tiers, storage, gpu_chunks, warm_up=0.0, chunk_tokens=1):
    """Run the turns through a GPU cache (LRU) and `tiers`.

    Returns counts of chunks from `warm_up` on, and one row per scrape.
    """
    gpu, router, count = OrderedDict(), Router(arm, tiers.capacity), Counter()
    dropped, series, files = set(), [], None
    for at, what, i in timeline(turns):
        clock.now, counted = at, at >= warm_up
        if counted and files is None:
            files = storage.count.copy()
        if what == "scrape":
            fill, *idle = tiers.scrape()
            count["gate changes"] += router.scrape(fill, *idle) and counted
            series.append((at, round(fill, 4), router.full, count[STORAGE]))
            storage.evict(tiers.__contains__)
            continue
        turn = turns[i]
        if what == "start":
            router.turn_starts(turn)
            limit = (turn.tokens - 1) // chunk_tokens  # the last token is computed
            on_gpu = 0
            while on_gpu < limit and turn.chunks[on_gpu] in gpu:
                on_gpu += 1
            missing = [c for c in turn.chunks[on_gpu:limit] if c in storage.deleted]
            found = tiers.start(i, turn, on_gpu, limit, router.lease_s(turn))
            where = [GPU] * on_gpu + found + [LOST] * (limit - on_gpu - len(found))
            for tier in (GPU, CPU):
                storage.used([c for c, t in zip(turn.chunks, where) if t == tier], tier)
            if counted:
                count["prompt"] += turn.tokens / chunk_tokens
                _tally(count, turn, where, dropped, missing)
            dropped.difference_update(turn.chunks)
        else:
            tiers.finish(i)
            if router.turn_ends(turn):
                gone = tiers.act("cpu.invalidate", turn.session)
                dropped.update(gone)
                count["dropped"] += len(gone) * counted
            elif turn.session is not None and turn.returns is None and arm.at_end:
                tiers.act(arm.at_end, turn.session)
        for chunk in reversed(turn.chunks):  # the end of a prompt is evicted first
            gpu[chunk] = None
            gpu.move_to_end(chunk)
        while len(gpu) > gpu_chunks:
            gpu.popitem(last=False)
    storage.count.subtract(files)
    count.update({f"files {what}": n for what, n in storage.count.items()})
    return count, series


def _tally(count, turn, where, dropped, missing):
    """Count where a turn's chunks were; `where` has one tier per chunk."""
    count.update(tier for tier in where if tier != LOST)
    read = {c for c, tier in zip(turn.chunks, where) if tier == STORAGE}
    count["dropped, read again"] += len(read & dropped)
    lost = {c for c, tier in zip(turn.chunks, where) if tier == LOST}
    count["deleted, missed"] += len(lost.intersection(missing))
    if back := where[: turn.reused]:  # what the session's previous turn had
        count["back"] += len(back)
        count.update(f"back {tier}" for tier in back)


# --- traces --------------------------------------------------------------------------


def tracelab(path):
    """TraceLab: per developer, the rounds of their coding agents by arrival.

    https://github.com/uw-syfi/TraceLab (CC BY 4.0), `syfi_coding_trace.jsonl.gz`. It
    has token counts and no text: a round shares the prompt of the round before it, or
    the recorded cached prefix when the prompt got shorter (a compaction).
    """
    sessions = defaultdict(list)
    with gzip.open(path, "rt") as file:
        for row in map(json.loads, file):
            times = {"in": [], "out": []}
            for event in row["timing_events"] or ():
                kind = event["event_type"]
                if kind in ("user_message", "tool_result"):
                    times["in"].append(event["timestamp"])
                elif kind in ("reasoning", "text", "tool_call"):
                    times["out"].append(event["timestamp"])
            if not times["in"] or not row["input_tokens_total"]:
                continue
            start = seconds(max(times["in"]))
            end = max(start, seconds(max(times["out"] or times["in"])))
            key = row["user"], row["session_id"], row["model"]
            sessions[key].append(
                (
                    start,
                    end,
                    row["input_tokens_total"],
                    row["prefix_tokens"],
                    bool(row["tools"]),
                )
            )
    rounds = defaultdict(list)
    for (user, *session), rows in sessions.items():
        before = 0
        for start, end, tokens, cached, tool in sorted(rows):
            shared = before if tokens >= before else min(cached, before)
            rounds[user].append((start, end, tuple(session), tokens, shared, tool))
            before = tokens
    return [sorted(rows) for rows in rounds.values()]


def seconds(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def mooncake(path):
    """Mooncake: the turns of a chat or agent service, as hashes of 512-token blocks.

    https://github.com/kvcache-ai/Mooncake, FAST25-release/traces. A session is a chain
    of prompts that each contain all full blocks of the one before. A turn ends when it
    arrives, because the trace has no end times.
    """
    with open(path) as file:
        rows = [json.loads(line) for line in file]
    rows = [r for r in rows if r["input_length"] <= 32_768]
    rows.sort(key=lambda row: row["timestamp"])
    ids, prompts = {}, []
    for row in rows:
        prefix, chunks = None, []
        for block in row["hash_ids"][: row["input_length"] // 512]:
            prefix = ids.setdefault((prefix, block), len(ids))
            chunks.append(prefix)
        prompts.append(chunks)
    follower, last_user = [None] * len(rows), {}
    for i in reversed(range(len(rows))):
        if prompts[i]:
            follower[i] = last_user.get(prompts[i][-1])
        last_user.update(dict.fromkeys(prompts[i], i))
    session, before = list(range(len(rows))), {}
    for i, j in enumerate(follower):
        if j is not None and j not in before:
            session[j], before[j] = session[i], i
    turns = []
    for i, (row, chunks, j) in enumerate(zip(rows, prompts, follower)):
        at = row["timestamp"] / 1000
        goes_on = j is not None and before[j] == i
        turns.append(
            Turn(
                at,
                at,
                row["input_length"],
                chunks,
                session[i],
                reused=len(prompts[before[i]]) if i in before else 0,
                kept=len(chunks) if goes_on else 0,
                returns=rows[j]["timestamp"] / 1000 if goes_on else None,
            )
        )
    return turns


def stretches(
    developers, counts, hours, seed, chunk_tokens, background=0.0, pauses=(1.0, 1.0)
):
    """Turns of random stretches of recorded work, many at the same time.

    A stretch is a window of `hours` of one developer's time with at least one round in
    it. `counts` says how many run in each window of the replay, one after another. Each
    copy gets sessions and text of its own, so two stretches share no KV. `background`
    one-off prompts of 60,000 tokens come with each turn, the mix of
    llm-d.github.io#568. `pauses` stretches the time after a tool call and after an
    answer; what moves past the end of the window is cut.
    """
    rng, new_id, window = random.Random(seed), itertools.count(), hours * 3600
    windows = [
        (rounds, number)
        for rounds in developers
        for number in sorted({int(start // window) for start, *_ in rounds})
    ]
    turns, session_ids = [], itertools.count()
    for position, count in enumerate(counts):
        for rounds, number in rng.choices(windows, k=count):
            sessions = defaultdict(list)
            for start, end, name, *rest in rounds:
                if start // window == number:
                    shift = (position - number) * window
                    sessions[name].append((start + shift, end + shift, *rest))
            for own in sessions.values():
                own = _with_pauses(own, *pauses)
                played = _session(own, next(session_ids), new_id, chunk_tokens)
                turns += (t for t in played if t.start < (position + 1) * window)
    for turn in rng.sample(turns, k=int(background * len(turns))):
        chunks = list(itertools.islice(new_id, 60_000 // chunk_tokens))
        turns.append(Turn(turn.start, turn.end, 60_000, chunks, None))
    return sorted(turns, key=lambda turn: turn.start)


def _with_pauses(rounds, after_tool, after_answer):
    """The rounds of a session with its pauses times these factors."""
    moved, shift = [], 0.0
    for i, (start, end, *sizes, tool) in enumerate(rounds):
        moved.append((start + shift, end + shift, *sizes, tool))
        if i + 1 < len(rounds):
            pause = max(0.0, rounds[i + 1][0] - end)
            shift += pause * ((after_tool if tool else after_answer) - 1)
    return moved


def _session(rounds, session, new_id, chunk_tokens):
    """The turns of one session, with new chunk ids where its prompt is new."""
    prompts, shared = [[]], []
    for _, _, tokens, common, _ in rounds:
        shared.append(min(common // chunk_tokens, len(prompts[-1])))
        fresh = itertools.islice(new_id, tokens // chunk_tokens - shared[-1])
        prompts.append(prompts[-1][: shared[-1]] + list(fresh))
    for i, (start, end, tokens, _, tool) in enumerate(rounds):
        kept, returns = 0, None
        if i + 1 < len(rounds):
            kept, returns = shared[i + 1], max(end, rounds[i + 1][0])
        chunks = prompts[i + 1]
        yield Turn(start, end, tokens, chunks, session, shared[i], kept, returns, tool)


# --- command line --------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("trace", type=Path, help="TraceLab .jsonl.gz or Mooncake .jsonl")
    add("--arms", nargs="+", default=list(ARMS), choices=ARMS, metavar="ARM")
    add("--draws", type=int, default=10, help="random samples of the trace")
    add(
        "--pressure",
        nargs="+",
        type=float,
        default=[1.0],
        help="mean parked KV over the CPU tier; sets the tier's size for each draw",
    )
    add("--cpu-tokens", type=float, help="size of the CPU tier, instead of --pressure")
    add("--cpu-over-gpu", type=float, default=12.0, help="CPU tier over GPU cache")
    add(
        "--developers",
        nargs="+",
        type=int,
        default=[40],
        help="TraceLab stretches in each window, one window after another",
    )
    add("--hours", type=float, default=1.5, help="length of a window")
    add("--warm-up", type=float, default=0.5, help="hours that are not counted")
    add("--background", type=float, default=0.0, help="one-off prompts per turn")
    add(
        "--pauses",
        nargs=2,
        type=float,
        default=[1.0, 1.0],
        metavar=("TOOL", "ANSWER"),
        help="factors for the pauses after a tool call and after an answer",
    )
    add("--chunk", type=int, default=2048, help="tokens per chunk (Mooncake: 512)")
    add("--storage", type=float, default=math.inf, help="size in CPU tiers, 0: none")
    add("--hot", type=float, default=60, help="minutes a file is safe after its stamp")
    add(
        "--renew",
        nargs="+",
        type=float,
        default=[0.0],
        help="minutes between two renewals of a file's time stamp",
    )
    add(
        "--renew-on",
        nargs="*",
        default=[],
        choices=[CPU, GPU],
        help="renew the stamp also when a turn finds the chunk there",
    )
    add("--oldest-first", action="store_true", help="order of the storage evictor")
    add("--bands", nargs="*", type=float, help="age bands of its queue, in minutes")
    add("--queue", type=float, default=0.1, help="share of the files in that queue")
    add("--swap", action="store_true", help="a full queue swaps young files for older")
    add("--scan", type=int, default=10, help="files the crawlers see for each deletion")
    add("--engine", action="store_true", help="vLLM's managers, not the stand-in")
    add("--series", action="store_true", help="keep one row per metrics scrape")
    args = parser.parse_args()

    coding = args.trace.suffix == ".gz"
    source = tracelab(args.trace) if coding else mooncake(args.trace)
    chunk = args.chunk if coding else 512
    warm_up = 3600 * args.warm_up
    until = 3600 * args.hours * (len(args.developers) if coding else 1)
    backend = Model
    if args.engine:
        from engine import Engine as backend
    order = "oldest first" if args.oldest_first else "discovery"
    if args.bands is not None:
        order = f"{len(args.bands) + 1} bands, queue of {args.queue:.0%}"
        order += ", swap" if args.swap else ""
    for draw in range(args.draws):
        if coding:
            size = args.developers, args.hours
            mix = args.background, args.pauses
            turns = stretches(source, *size, draw, chunk, *mix)
        else:
            turns = sample_sessions(source, draw)
        parked = mean_parked(turns, warm_up, until)
        pressures = args.pressure
        if args.cpu_tokens:
            pressures = [parked * chunk / args.cpu_tokens]
        for pressure, renew, name in itertools.product(
            pressures, args.renew, args.arms
        ):
            tier = round(parked / pressure)
            gpu = round(tier / args.cpu_over_gpu)
            storage = Storage(
                args.storage * tier,
                60 * args.hot,
                60 * renew,
                args.renew_on,
                args.oldest_first,
            )
            if args.bands is not None:
                borders = [60 * minutes for minutes in args.bands]
                storage.queue = AgeBands(borders, args.queue, args.swap, args.scan)
            tiers = backend(tier, storage)
            count, series = replay(
                turns, ARMS[name], tiers, storage, gpu, warm_up, chunk
            )
            row = {
                "trace": args.trace.name, "arm": name, "draw": draw,
                "pressure": pressure, "background": args.background,
                "pauses": args.pauses,
                "developers": args.cpu_tokens and args.developers[0],
                "cpu_over_gpu": args.cpu_over_gpu, "renew": renew,
                "renew_on": args.renew_on, "order": order,
                "seconds": until - warm_up, "chunk_tokens": chunk,
                "cpu_tokens": tier * chunk, "gpu_tokens": gpu * chunk,
                "turns": len(turns), **count,
            }  # fmt: skip
            if args.series:
                row["series"] = series
            print(json.dumps(row), flush=True)


def sample_sessions(turns, seed, share=0.5):
    """A random half of the sessions, at their own times."""
    rng = random.Random(seed)
    chosen = {s for s in sorted({t.session for t in turns}) if rng.random() < share}
    return [turn for turn in turns if turn.session in chosen]


if __name__ == "__main__":
    main()
