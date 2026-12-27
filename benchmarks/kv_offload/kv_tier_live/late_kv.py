# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How late does KV arrive that was asked for ahead of time, on a busy engine?

Sessions of 16k and 30k tokens lie on NVMe only: the GPU cache and the CPU tier are
too small to keep them. The batch is full, and 0, 32 or 128 more requests wait. Then
one of three things happens for a session: nothing, a warm-up (its prompt with
max_tokens=1), or a small request that carries `cpu.prefetch` with the session's
block hashes (vLLM #70499). Its next turn comes 5 or 30 s later. The time at which
its KV is in CPU memory comes from the engine's KV events.

    python late_kv.py --prepare --model M --fs-root /nvme/fs_tier --out prepared.json
    python late_kv.py --arms nothing warm-up prefetch --model M \\
        --fs-root /nvme/fs_tier --out late.json
"""

import argparse
import asyncio
import json
import os
import random
import shutil

import engine as E

SIZES = (16_384, 30_720)  # tokens of a session
GAPS = (5, 30)  # seconds between the ask and the session's next turn
QUEUES = (0, 32, 128)  # requests that wait behind a full batch
SLOTS = 32
GPU_TOKENS = 163_840
SPACING = (
    6  # seconds between two measurements; they overlap, each with a session of its own
)


def draw(name, length):
    return random.Random(f"late-{name}").choices(range(1000, 100_000), k=length)


def tier(a, cpu_gib, mode):
    return {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": int(cpu_gib * 2**30),
        "eviction_policy": "lru",
        "secondary_tiers": [{"type": "fs", "root_dir": a.fs_root, "access_mode": mode}],
    }


def make_sessions(a):
    sessions = []
    for size in SIZES:
        for i in range(a.sessions):
            tokens = draw(f"{size}-{i}", size)
            sessions.append(
                {
                    "name": f"{size}-{i}",
                    "size": size,
                    "tokens": tokens,
                    "hashes": E.block_hashes(tokens),
                    "used": -1.0,
                    "busy": False,
                }
            )
    return sessions


async def prepare(a):
    """Compute every session once and wait until its files are there."""
    assert os.path.basename(a.fs_root) == "fs_tier", "this folder is emptied"
    shutil.rmtree(a.fs_root, ignore_errors=True)
    os.makedirs(a.fs_root)
    sessions = make_sessions(a)
    llm = E.start(a.model, extra=tier(a, min(a.cpu_gib, 16), "readwrite"))
    for i in range(0, len(sessions), 2):
        await asyncio.gather(
            *(E.ask(llm, s["name"], s["tokens"], 1) for s in sessions[i : i + 2])
        )
        wanted = {h for s in sessions[: i + 2] for h in s["hashes"]}
        for attempt in range(300):
            missing = wanted - E.files(a.fs_root)
            if not missing:
                break
            await E.ask(
                llm, f"step{i}-{attempt}", draw(f"step{i}-{attempt}", 80), 1
            )  # keeps the engine stepping
            await E.sleep(0.2)
        else:
            raise SystemExit(
                f"{len(missing)} of {len(wanted)} blocks have no file: stores were "
                "dropped, or the hashes of this script are not the engine's"
            )
    llm.shutdown()
    return {"sessions": len(sessions), "files": len(wanted)}


class Load:
    """Keeps `total` requests in the engine, the measured ones included: a full batch
    and a queue of constant length."""

    def __init__(self, llm):
        self.llm, self.rng, self.total, self.inside, self.count, self.times = (
            llm,
            random.Random(6),
            0,
            0,
            0,
            [],
        )
        self.tasks = set()

    def fill(self, spread=False):
        while self.inside < self.total:
            self.count += 1
            out = self.rng.randint(1, 768) if spread else self.rng.randint(256, 768)
            self.inside += 1  # counted here: the task only runs after this loop
            task = asyncio.ensure_future(
                self._run(
                    f"load{self.count}",
                    self.rng.choices(range(1000, 100_000), k=512),
                    out,
                    (),
                    timed=True,
                )
            )
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

    async def ask(self, name, tokens, out, hints=()):
        self.inside += 1
        return await self._run(name, tokens, out, hints)

    async def _run(self, name, tokens, out, hints, timed=False):
        try:
            answer = await E.ask(self.llm, name, tokens, out, hints)
            if timed:
                self.times.append((E.now(), answer[0]))
            return answer
        finally:
            self.inside -= 1
            self.fill()


async def measure(a):
    sessions = make_sessions(a)
    missing = {h for s in sessions for h in s["hashes"]} - E.files(a.fs_root)
    assert not missing, f"{len(missing)} blocks have no file: run --prepare first"
    llm = E.start(
        a.model,
        GPU_TOKENS,
        extra=tier(a, a.cpu_gib, "read"),
        max_num_seqs=SLOTS,
        events_port=a.events_port,
    )
    events, load, rng = E.Events(llm, a.events_port), Load(llm), random.Random(66)
    await E.sleep(1)
    for i in range(4):
        await E.ask(llm, f"warm{i}", draw(f"warm{i}", 4096), 32)
    await E.sleep(1)
    assert events.on["CPU"], "no KV event for the CPU tier arrived"
    result = dict(
        model=a.model,
        arms=a.arms,
        cpu_gib=a.cpu_gib,
        gpu_tokens=GPU_TOKENS,
        slots=SLOTS,
        sessions=len(sessions),
        complete=False,
        rows=[],
        load={},
    )
    number = 0

    async def pick(size):
        """The session that rested longest and is only in storage."""
        for _ in range(600):
            for s in sorted(
                (s for s in sessions if s["size"] == size and not s["busy"]),
                key=lambda s: s["used"],
            ):
                if not events.resident(s["hashes"]):
                    s["busy"] = True
                    return s
            await E.sleep(0.5)
        raise RuntimeError(
            "every session is still in CPU memory after 5 minutes: "
            "more --sessions or a smaller --cpu-gib"
        )

    async def one(queue, arm, size, gap, s):
        nonlocal number
        number += 1
        name, begin, watch = (
            f"{arm}{number}",
            E.now(),
            events.watch(s["name"], s["hashes"]),
        )
        waiting, asked = E.metrics().get("vllm:num_requests_waiting", 0), None
        if arm == "warm-up":
            asked = asyncio.ensure_future(
                load.ask(name + "a", s["tokens"] + draw(name + "a", 64), 1)
            )
        elif arm == "prefetch":
            hint = ("cpu.prefetch", {"block_hashes": [h.hex() for h in s["hashes"]]})
            asked = asyncio.ensure_future(
                load.ask(name + "a", draw(name + "a", 64), 1, [hint])
            )
        await E.sleep(begin + gap - E.now())
        ttft, _, cached, _ = await load.ask(name, s["tokens"] + draw(name, 64), 1)
        answered = (await asked)[0] if asked else None
        await E.sleep(1)  # the last events
        result["rows"].append(
            dict(
                queue=queue,
                arm=arm,
                size=size,
                gap=gap,
                waiting=waiting,
                ttft=ttft,
                cached=cached,
                asked=answered,
                ready=watch["ready"] and watch["ready"] - begin,
                stores=watch["stores"],
                blocks=len(s["hashes"]),
            )
        )
        del events.watched[s["name"]]
        s["busy"], s["used"] = False, E.now()

    for queue in a.queues:
        load.total = SLOTS + queue
        load.fill(spread=True)
        await E.sleep(20)
        since, before = E.now(), E.metrics()
        cells = [
            (arm, size, gap) for arm in a.arms for size in SIZES for gap in GAPS
        ] * a.repeats
        rng.shuffle(cells)
        tasks, at = [], E.now()
        for arm, size, gap in cells:
            await E.sleep(at - E.now())
            tasks.append(
                asyncio.ensure_future(one(queue, arm, size, gap, await pick(size)))
            )
            at = max(at + SPACING, E.now())
        await asyncio.gather(*tasks)
        after, seconds = E.metrics(), E.now() - since
        waits = sorted(t for at, t in load.times if at >= since)
        result["load"][str(queue)] = dict(
            seconds=seconds,
            finished=len(waits),
            ttft_p50=waits[len(waits) // 2] if waits else None,
            moved={
                k: after[k] - before.get(k, 0)
                for k in after
                if "bytes" in k or "failures" in k
            },
        )
        result.update(complete=queue == a.queues[-1], events_lost=events.lost)
        with open(a.out, "w") as f:
            json.dump(result, f)
        print(
            "queue",
            queue,
            "rows",
            len(result["rows"]),
            "seconds",
            round(seconds),
            flush=True,
        )
    load.total = 0
    llm.shutdown()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--arms",
        nargs="+",
        default=["nothing", "warm-up", "prefetch"],
        choices=("nothing", "warm-up", "prefetch"),
    )
    p.add_argument("--model", required=True)
    p.add_argument("--fs-root", required=True)
    p.add_argument("--cpu-gib", type=float, default=32)
    p.add_argument("--sessions", type=int, default=16, help="per size")
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--queues", type=int, nargs="+", default=QUEUES)
    p.add_argument("--events-port", type=int, default=5557)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    result = asyncio.run(prepare(a) if a.prepare else measure(a))
    if a.prepare:
        with open(a.out, "w") as f:
            json.dump(result, f)
        print(result)
    os._exit(0)  # the background requests are of no interest any more
