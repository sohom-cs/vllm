# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Do main's cpu.* hints help on a real engine as they do in the replay?

Sends a phased sample of the public Mooncake conversation trace (its own arrival
times, prompts rebuilt from its block ids) to one vLLM engine with a CPU tier of
--ratio times the GPU cache and, with --storage, vLLM's file tier behind it. Every arm
gets the same requests:

    none        LRU, main's default
    retain      cpu.retain on every turn
    release     the same, and once a session is over the next request ends its lease
    invalidate  the same with cpu.invalidate, which drops its KV from CPU memory
    drop        cpu.retain on every turn, and the next request after ANY turn drops
                the KV of that session from CPU memory
    dropfull    the same, but only while the CPU tier was more than --gate full when
                the metrics were last read (every 15 s, as a router does)

    python live_replay.py --calibrate --model M --out cal.json
    python live_replay.py --arm none --trace conversation_trace.jsonl --model M \\
        --high 0.5 --out none.json
"""

import argparse
import asyncio
import contextlib
import functools
import hashlib
import json
import os
import random
import shutil
import time

import engine as E

ARMS = {  # what happens to a session's lease when it is over, and after every turn
    "none": ("", ""),
    "retain": ("", ""),
    "release": ("cpu.release", ""),
    "invalidate": ("cpu.invalidate", ""),
    "drop": ("", "always"),
    "dropfull": ("", "full"),
}
SCRAPE_S = 15  # a router reads the metrics this often
IDS = 512  # tokens per block id of the trace
FULL_GPU_TOKENS = 320_000  # GPU cache for the whole trace; a sample gets its share


def load(path, high, phase_s):
    """(arrival, input, output, block ids, session, continues, is a follow-up, tokens
    already seen, tokens a later request reads again), phases high/low/high/low/high."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    rows = sorted(
        (r for r in rows if r["input_length"] + r["output_length"] <= 32_768),
        key=lambda r: r["timestamp"],
    )
    chains = []
    for r in rows:
        prefix, chain = 0, []
        for block_id in r["hash_ids"][: r["input_length"] // IDS]:
            prefix = hash((prefix, block_id))
            chain.append(prefix)
        chains.append(chain)
    following, last_user = [None] * len(rows), {}
    for i in reversed(range(len(rows))):
        if chains[i]:
            following[i] = last_user.get(chains[i][-1])
        last_user.update(dict.fromkeys(chains[i], i))
    session = list(range(len(rows)))
    for i, j in enumerate(following):
        if j is not None:
            session[j] = session[i]
    follow_ups, begin, seen, out = (
        {j for j in following if j is not None},
        {},
        set(),
        [],
    )
    for i, r in enumerate(rows):
        at = r["timestamp"] / 1000
        begin.setdefault(session[i], at)
        phase = int(begin[session[i]] // phase_s)
        share = high if phase % 2 == 0 else high / 3
        draw = int(hashlib.sha256(str(session[i]).encode()).hexdigest()[:8], 16) / 2**32
        if at >= 5 * phase_s or draw >= share:
            continue
        known, limit = 0, (r["input_length"] - 1) // IDS
        while known < limit and chains[i][known] in seen:
            known += 1
        seen.update(chains[i])
        out.append(
            (
                at,
                r["input_length"],
                r["output_length"],
                r["hash_ids"],
                f"s{session[i]}",
                following[i] is not None,
                i in follow_ups,
                known * IDS,
                chains[i],
            )
        )
    last = {chunk: n for n, row in enumerate(out) for chunk in row[-1]}
    return [
        (*row[:-1], IDS * sum(last[chunk] > n for chunk in row[-1]))
        for n, row in enumerate(out)
    ]


@functools.cache
def block_tokens(block_id):
    return random.Random(block_id).choices(range(1000, 100_000), k=IDS)


def tokens_of(block_ids, length):
    return [t for block_id in block_ids for t in block_tokens(block_id)][:length]


async def calibrate(a):
    llm = E.start(a.model, max_len=32_768)
    rng = random.Random(1)
    prompts = [rng.choices(range(1000, 100_000), k=8192) for _ in range(34)]
    await asyncio.gather(
        *(E.ask(llm, f"w{i}", p, 1) for i, p in enumerate(prompts[:2]))
    )
    begin = time.perf_counter()
    await asyncio.gather(
        *(E.ask(llm, f"c{i}", p, 1) for i, p in enumerate(prompts[2:]))
    )
    rate = 32 * 8192 / (time.perf_counter() - begin)
    llm.shutdown()
    return {"prefill_tokens_per_s": round(rate)}


class Files:
    """The storage tier has no eviction. This deletes what no later request reads."""

    def __init__(self, folder):
        self.folder, self.keep, self.old = folder, set(), set()
        assert os.path.basename(folder) == "fs_tier", "this folder is emptied"
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)

    def tidy(self):
        paths = {
            n[:-4]: os.path.join(d, n)
            for d, _, names in os.walk(self.folder)
            for n in names
            if n.endswith(".bin")
        }
        useless = {name for name in paths if bytes.fromhex(name) not in self.keep}
        for name in useless & self.old:  # they were here 20 s ago already
            os.unlink(paths[name])
        self.old = useless
        if shutil.disk_usage(self.folder).free < 8e9:
            print("less than 8 GB of disk left, the arm stops", flush=True)
            os._exit(3)


async def replay(a):
    requests = load(a.trace, a.high, a.phase)
    gpu_tokens = max(73_728, int(FULL_GPU_TOKENS * a.high) // 512 * 512)
    cpu_bytes = int(a.ratio * gpu_tokens) // 512 * 512 * a.kv_bytes
    at_end, drop = ARMS[a.arm]
    ttl = a.ttl or (3600 if drop else 300)
    files = Files(a.storage) if a.storage else None
    tier = (
        {
            "spec_name": "TieringOffloadingSpec",
            "secondary_tiers": [{"type": "fs", "root_dir": a.storage}],
        }
        if files
        else {}
    )
    llm = E.start(
        a.model,
        gpu_tokens,
        extra={"cpu_bytes_to_use": cpu_bytes, "eviction_policy": "lru", **tier},
    )
    for i in range(4):  # compile and warm up with prompts that are not in the trace
        await E.ask(
            llm,
            f"warm{i}",
            random.Random(-1 - i).choices(range(1000, 100_000), k=4096),
            32,
        )
    start, rows, series, stop = E.now() + 1, [], [], asyncio.Event()
    due, running, full, drops = (
        {},
        {},
        False,
        0,
    )  # actions the next request carries; turns per session in the engine

    def hints(session):
        nonlocal drops
        if a.arm == "none":
            return []
        actions = [("cpu.retain", {"lease_id": session, "ttl_s": ttl})]
        for s, action in due.items():
            if not running.get(s):  # a session that has come back keeps its KV
                actions.append((action, {"lease_id": s}))
                drops += 1
        due.clear()
        return actions

    async def one(
        n, at, length, output, block_ids, session, continues, follow_up, seen, kept
    ):
        await E.sleep(start + at - E.now())
        prompt = tokens_of(block_ids, length)
        hashes = E.block_hashes(prompt) if files else []
        if files:
            files.keep.update(hashes[: kept // E.BLOCK])
        running[session] = running.get(session, 0) + 1
        ttft, e2e, cached, generated = await E.ask(
            llm, f"{a.arm}-{n}", prompt, output, hints(session), session
        )
        running[session] -= 1
        if files:
            files.keep.difference_update(hashes[kept // E.BLOCK :])
        if at_end and not continues:
            due[session] = at_end
        elif drop == "always" or (drop == "full" and full):
            due[session] = "cpu.invalidate"
        rows.append(
            dict(
                n=n,
                at=at,
                input=length,
                output=generated,
                session=session,
                continues=continues,
                follow_up=follow_up,
                seen=seen,
                cached=cached,
                ttft=ttft,
                e2e=e2e,
            )
        )

    async def watch():
        nonlocal full
        scraped = tidied = 0
        while not stop.is_set():
            at, numbers = E.now() - start, E.metrics()
            if at >= scraped + SCRAPE_S:
                scraped, full = (
                    at,
                    numbers.get("vllm:kv_offload_cpu_cache_resident_perc", 0) > a.gate,
                )
            if files and at >= tidied + 20:
                tidied = at
                await asyncio.to_thread(files.tidy)
            series.append({"at": at, "full": full, "drops": drops, **numbers})
            with contextlib.suppress(asyncio.TimeoutError):  # noqa: UP041, Python 3.10
                await asyncio.wait_for(stop.wait(), 5 / E.SPEED)

    watcher = asyncio.create_task(watch())
    results = await asyncio.gather(
        *(one(n, *r) for n, r in enumerate(requests)), return_exceptions=True
    )
    errors = [repr(r) for r in results if isinstance(r, BaseException)]
    stop.set()
    await watcher
    llm.shutdown()
    return dict(
        arm=a.arm,
        model=a.model,
        high=a.high,
        phase_s=a.phase,
        gpu_tokens=gpu_tokens,
        cpu_bytes=cpu_bytes,
        ratio=a.ratio,
        ttl_s=ttl,
        gate=a.gate,
        storage=bool(files),
        kv_bytes=a.kv_bytes,
        requests=len(requests),
        errors=errors[:5],
        num_errors=len(errors),
        rows=sorted(rows, key=lambda r: r["n"]),
        series=series,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--arm", choices=tuple(ARMS))
    p.add_argument("--model", required=True)
    p.add_argument("--trace")
    p.add_argument(
        "--high",
        type=float,
        default=0.5,
        help="share of the sessions in the busy phases",
    )
    p.add_argument(
        "--phase", type=int, default=600, help="seconds per phase, five phases"
    )
    p.add_argument(
        "--ratio", type=float, default=4, help="CPU tier as a multiple of the GPU cache"
    )
    p.add_argument(
        "--storage", help="folder of a file tier behind the CPU tier; it is emptied"
    )
    p.add_argument(
        "--gate",
        type=float,
        default=0.9,
        help="dropfull: fill level above which turns drop their KV",
    )
    p.add_argument(
        "--ttl",
        type=int,
        help="seconds of a lease; default 300, or 3600 for drop and dropfull",
    )
    p.add_argument(
        "--kv-bytes", type=int, default=57_344, help="KV bytes per token of the model"
    )
    p.add_argument("--out", required=True)
    a = p.parse_args()
    result = asyncio.run(calibrate(a) if a.calibrate else replay(a))
    with open(a.out, "w") as f:
        json.dump(result, f)
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "series")}))
