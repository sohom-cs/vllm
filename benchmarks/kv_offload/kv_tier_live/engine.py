# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's AsyncLLM in this process, or with DRY=1 a stand-in without a GPU.

`kv_hints` has no HTTP field on main yet, so the drivers call the engine directly."""

import asyncio
import hashlib
import os
import threading
import time
from collections import OrderedDict

DRY = os.environ.get("DRY") == "1"
SPEED = (
    float(os.environ.get("DRY_SPEED", 200)) if DRY else 1.0
)  # the stand-in's clock runs faster
BLOCK = 512 if DRY else 64


def now():
    return time.perf_counter() * SPEED


async def sleep(seconds):
    await asyncio.sleep(max(0, seconds) / SPEED)


def start(
    model,
    gpu_tokens=None,
    max_len=32_768,
    extra=None,
    max_num_seqs=128,
    events_port=None,
):
    """`extra`: the OffloadingConnector's options, None for no connector.
    `events_port`: publish KV events there."""
    if DRY:
        return Fake(gpu_tokens or 200_000, extra, max_num_seqs)
    from vllm.config import KVTransferConfig
    from vllm.config.kv_events import KVEventsConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    connector = extra and KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )
    if events_port:
        os.environ["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = (
            "0"  # whole hashes, the engine core inherits it
        )
    events = events_port and KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=f"tcp://*:{events_port}",
        topic="kv",
    )
    args = AsyncEngineArgs(
        model=model,
        block_size=BLOCK,
        max_model_len=max_len,
        max_num_seqs=max_num_seqs,
        seed=0,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        kv_transfer_config=connector or None,
        num_gpu_blocks_override=gpu_tokens and gpu_tokens // BLOCK,
        kv_events_config=events or None,
    )
    return AsyncLLM.from_engine_args(args)


async def ask(engine, rid, tokens, out_tokens, hints=(), session=None):
    """One request, with `hints` as (action type, payload) pairs. Returns time to first
    token and to the last (s), cached prompt tokens, output tokens."""
    if DRY:
        return await engine.ask(rid, tokens, out_tokens, hints)
    from vllm import SamplingParams
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

    envelope = KvHintsEnvelope(
        "0.1",
        rid,
        [KvHintAction(str(i), h[0], "1.0", h[1]) for i, h in enumerate(hints)],
    )
    params = SamplingParams(
        max_tokens=out_tokens, ignore_eos=True, temperature=0, detokenize=False
    )
    begin, first, answer = time.perf_counter(), None, None
    async for output in engine.generate(
        {"prompt_token_ids": tokens},
        params,
        rid,
        session_id=session,
        kv_hints=envelope if hints else None,
    ):
        first, answer = first or time.perf_counter(), output
    end, tokens = time.perf_counter(), len(answer.outputs[0].token_ids)
    return first - begin, end - begin, answer.num_cached_tokens or 0, tokens


def metrics():
    """Sum of every vllm:* sample by name (no histogram buckets)."""
    if DRY:
        return dict(Fake.numbers)
    from prometheus_client import REGISTRY

    totals = {}
    for family in REGISTRY.collect():
        for s in family.samples:
            if s.name.startswith("vllm:") and not s.name.endswith(
                ("_bucket", "_created")
            ):
                key = s.name + "".join(
                    f"|{k}={v}"
                    for k, v in sorted(s.labels.items())
                    if k in ("ever_used", "transfer_type", "tier")
                )
                totals[key] = totals.get(key, 0) + s.value
    return totals


def block_hashes(tokens):
    """The hash of every full block of a prompt, as the engine computes it."""
    if DRY:

        def digest(parent, block):
            return hashlib.sha256(repr((parent, block[::37])).encode()).digest()
    else:
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash

        function = get_hash_fn_by_name("sha256")
        init_none_hash(function)

        def digest(parent, block):
            return hash_block_tokens(function, parent, block)

    hashes, parent = [], None
    for i in range(0, len(tokens) - BLOCK + 1, BLOCK):
        parent = digest(parent, tokens[i : i + BLOCK])
        hashes.append(parent)
    return hashes


def files(folder):
    """The block hashes the fs tier has files for."""
    return {
        bytes.fromhex(n[:-4])
        for _, _, names in os.walk(folder)
        for n in names
        if n.endswith(".bin")
    }


class Events:
    """Which blocks are on the GPU and in CPU memory, from the engine's KV events."""

    def __init__(self, engine, port):
        self.on = {"GPU": set(), "CPU": set()}
        self.watched, self.batches, self.lost = {}, 0, 0
        if DRY:
            engine.events = self
        else:
            threading.Thread(target=self._listen, args=(port,), daemon=True).start()

    def _listen(self, port):
        import msgspec
        import zmq

        from vllm.distributed.kv_events import (
            AllBlocksCleared,
            BlockRemoved,
            BlockStored,
            KVEventBatch,
        )

        socket = zmq.Context.instance().socket(zmq.SUB)
        socket.set_hwm(0)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.connect(f"tcp://127.0.0.1:{port}")
        decode, expected = msgspec.msgpack.Decoder(type=KVEventBatch).decode, None
        while True:
            _, number, payload = socket.recv_multipart()
            number = int.from_bytes(number, "big")
            self.lost += 0 if expected is None else number - expected
            expected, self.batches = number + 1, self.batches + 1
            for event in decode(payload).events:
                if isinstance(event, BlockStored):
                    self.stored(event.medium, event.block_hashes)
                elif isinstance(event, BlockRemoved):
                    self.removed(event.medium, event.block_hashes)
                elif isinstance(event, AllBlocksCleared):
                    self.on = {"GPU": set(), "CPU": set()}

    def stored(self, medium, hashes):
        if medium not in self.on:
            return
        self.on[medium].update(hashes)
        if medium == "CPU":
            for watch in list(self.watched.values()):
                found = watch["all"].intersection(hashes)
                watch["stores"] += len(found)
                watch["missing"] -= found
                if found and not watch["missing"] and watch["ready"] is None:
                    watch["ready"] = now()

    def removed(self, medium, hashes):
        if medium in self.on:
            self.on[medium].difference_update(hashes)

    def resident(self, hashes):
        return sum(h in self.on["GPU"] or h in self.on["CPU"] for h in hashes)

    def watch(self, name, hashes):
        """From now on: when have all of `hashes` reached CPU memory, and how many
        blocks went there in total?"""
        self.watched[name] = watch = {
            "all": set(hashes),
            "missing": set(hashes),
            "stores": 0,
            "ready": None,
        }
        return watch


class Fake:
    """Two LRU caches, files, run slots and a queue at 15k tokens/s of prefill.
    It checks the drivers and says nothing about vLLM."""

    numbers = {}

    def __init__(self, gpu_tokens, extra, slots):
        extra = extra or {}
        tier = (extra.get("secondary_tiers") or [{}])[0]
        self.caches = {"GPU": OrderedDict(), "CPU": OrderedDict()}
        self.sizes = {
            "GPU": gpu_tokens // BLOCK,
            "CPU": extra.get("cpu_bytes_to_use", 0) // (56 * 1024 * BLOCK),
        }
        self.folder, self.writes = (
            tier.get("root_dir"),
            tier.get("access_mode") != "read",
        )
        self.leases, self.events = {}, None
        self.gpu, self.slots, self.waiting = asyncio.Lock(), asyncio.Semaphore(slots), 0
        Fake.numbers = {}

    def _file(self, chunk):
        return os.path.join(self.folder, chunk.hex() + ".bin")

    def _put(self, medium, chunks):
        cache, new = (
            self.caches[medium],
            [c for c in chunks if c not in self.caches[medium]],
        )
        for c in reversed(chunks):
            cache.pop(c, None)
            cache[c] = None
        gone = [
            cache.popitem(last=False)[0] for _ in range(len(cache) - self.sizes[medium])
        ]
        if self.events:
            self.events.stored(medium, new)
            self.events.removed(medium, gone)
        Fake.numbers["vllm:kv_offload_cpu_cache_resident_perc"] = len(
            self.caches["CPU"]
        ) / max(1, self.sizes["CPU"])

    async def _read(self, chunks):
        chunks = [c for c in chunks if c not in self.caches["CPU"]]
        await sleep(0.05 + 0.008 * len(chunks))
        self._put("CPU", chunks)
        key = "vllm:kv_offload_tiering_read_bytes_total|tier=1:fs"
        Fake.numbers[key] = Fake.numbers.get(key, 0) + len(chunks) * BLOCK * 57344

    async def ask(self, rid, tokens, out_tokens, hints):
        chain, begin, tasks = block_hashes(tokens), now(), []
        for (
            action,
            payload,
        ) in hints:  # like vLLM when the request arrives, before it waits
            if action == "cpu.prefetch":
                tasks.append(
                    asyncio.ensure_future(
                        self._read([bytes.fromhex(h) for h in payload["block_hashes"]])
                    )
                )
            elif action != "cpu.retain":
                for c in self.leases.pop(payload["lease_id"], ()):
                    if action == "cpu.invalidate" and not any(
                        c in held for held in self.leases.values()
                    ):
                        self.caches["CPU"].pop(c, None)
        self.waiting += 1
        Fake.numbers["vllm:num_requests_waiting"] = self.waiting
        async with self.slots:
            self.waiting -= 1
            hit, limit, gpu, cpu = (
                0,
                (len(tokens) - 1) // BLOCK,
                self.caches["GPU"],
                self.caches["CPU"],
            )
            while hit < limit and (
                chain[hit] in gpu
                or chain[hit] in cpu
                or (self.folder and os.path.exists(self._file(chain[hit])))
            ):
                hit += 1
            slow = [c for c in chain[:hit] if c not in gpu and c not in cpu]
            if slow:
                await self._read(slow)
            async with self.gpu:
                await sleep(
                    0.02
                    + (len(tokens) - hit * BLOCK) / 15_000
                    + 0.0015 * sum(c not in gpu for c in chain[:hit])
                )
            for medium in ("GPU", "CPU"):
                self._put(medium, chain)
            if self.folder and self.writes:
                for c in chain:
                    open(self._file(c), "w").close()
            for action, payload in hints:
                if action == "cpu.retain":
                    self.leases.setdefault(payload["lease_id"], set()).update(chain)
            ttft = now() - begin
            await sleep(out_tokens * 0.02)
        return ttft, now() - begin, hit * BLOCK, out_tokens

    async def reset_prefix_cache(
        self, reset_running_requests=False, reset_connector=False
    ):
        for medium in ("GPU", "CPU")[: 2 if reset_connector else 1]:
            self.caches[medium].clear()
        return True

    def shutdown(self):
        pass
