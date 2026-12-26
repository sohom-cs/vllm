# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's own tiering manager as a backend of the replay, without a GPU or a model.

`Engine` makes the calls that the offloading connector makes for one request: look up
the chunks after the GPU hit, commit them (which promotes those in storage), load, store
the rest and finish. Every transfer completes at once.
"""

import threading
from types import SimpleNamespace

import numpy as np
from replay import CPU, STORAGE, Storage, clock

from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    Medium,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    get_offload_block_hash,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import manager as cpu_manager
from vllm.v1.kv_offload.cpu import retention
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

# Leases and idle times run on the trace's clock.
retention.time = clock  # ty: ignore[invalid-assignment]
cpu_manager.monotonic = clock.monotonic  # ty: ignore[invalid-assignment]

TIERS = {CacheHitSource.HOST: CPU, CacheHitSource.DISK: STORAGE}


def key_of(chunk):
    return make_offload_key(chunk.to_bytes(8, "big"), 0)


def chunk_of(key):
    return int.from_bytes(get_offload_block_hash(key), "big")


class StorageTier(ExampleSecondaryTierManager):
    """The in-memory example tier, with the replay's `Storage` as its files."""

    medium = Medium.STORAGE
    files: Storage

    def lookup(self, keys, req_context):
        return [
            LookupResult.HIT if chunk_of(key) in self.files else LookupResult.MISS
            for key in keys
        ]

    def submit_store(self, job_metadata):
        super().submit_store(job_metadata)
        for key in job_metadata.keys:
            self.files.store(chunk_of(key))

    def submit_load(self, job_metadata):
        super().submit_load(job_metadata)
        for key in job_metadata.keys:
            self.files.touch(chunk_of(key))


class Engine:
    """Same interface as `Model` in replay.py."""

    def __init__(self, capacity, storage):
        self.capacity = capacity
        view = memoryview(np.zeros((capacity, 1), dtype=np.uint8))
        region = SimpleNamespace(create_kv_memoryview=lambda: view)
        lock = threading.Lock()
        self.cpu = CPUPrimaryTierOffloadingManager(
            capacity,
            region,  # ty: ignore[invalid-argument-type]
            enable_events=True,
        )
        tier = StorageTier(
            None,  # ty: ignore[invalid-argument-type]
            ParentContext(lock, view),
            "storage",
        )
        tier.files = storage
        self.manager = TieringOffloadingManager(lock, self.cpu, [tier])
        self.running = {}
        self.fill, self.idle = 0.0, []

    def __contains__(self, chunk):
        return self.cpu.is_evictable(key_of(chunk)) is not None

    def start(self, name, turn, on_gpu, limit, lease_s):
        ctx = self._request(
            name, turn.session, "cpu.retain" if lease_s else None, ttl_s=lease_s
        )
        self.running[name] = ctx
        keys = [key_of(chunk) for chunk in turn.chunks]
        position = {key: i + 1 for i, key in enumerate(keys)}
        results = self.manager.lookup(keys[on_gpu:limit], ctx)
        misses = (i for i, r in enumerate(results) if r is LookupResult.MISS)
        hit = on_gpu + next(misses, len(results))
        found = []
        if loaded := keys[on_gpu:hit]:
            ends = [position[key] for key in loaded]
            hits = self.manager.commit_hits(loaded, ends, ctx)
            # This step submits the promotions, the next has them.
            if hits is not None and not hits.readable:
                self._end_step(ctx.req_id)
                hits = self.manager.commit_hits(loaded, ends, ctx)
            assert hits is not None and hits.readable
            found = [TIERS[hits.sources[key]] for key in loaded]
            self.manager.prepare_load(loaded, ends, ctx)
            self._transferred(loaded, position, ctx, None)
        if offered := keys[hit:] if loaded else keys:
            ends = [position[key] for key in offered]
            trigger = StoreTrigger.ON_COMPUTE
            output = self.manager.prepare_store(offered, ends, ctx, trigger=trigger)
            assert output is not None and not output.keys_to_retry
            self._transferred(output.keys_to_store, position, ctx, trigger)
        self._end_step()
        return found

    def finish(self, name):
        self.manager.on_request_finished(self.running.pop(name))
        self._end_step()

    def act(self, action, session):
        """Send an action for a session's lease on a request without a prompt."""
        list(self.manager.take_events())
        ctx = self._request(f"{action} {session}", None, action, lease_id=str(session))
        self.manager.on_request_finished(ctx)
        events = self.manager.take_events()
        return [
            chunk_of(key) for event in events if event.removed for key in event.keys
        ]

    def scrape(self):
        self._end_step()
        self._read(self.manager.get_stats())
        idle, self.idle = self.idle, []
        return self.fill, sum(idle), len(idle)

    def _request(self, name, session, action, **payload):
        actions = [KvHintAction("a", action, "1.0", payload)] if action else []
        ctx = ReqContext(
            str(name),
            kv_hints=KvHintsEnvelope("0.1", str(name), actions),
            session_id=None if session is None else str(session),
        )
        self.manager.on_new_request(ctx)
        return ctx

    def _transferred(self, keys, position, ctx, trigger):
        done = CompletedTransfer(keys, [position[key] for key in keys], ctx, trigger)
        self._read(self.manager.on_step_end(StepEndContext([done])).stats)

    def _end_step(self, *live_plans):
        self.manager.on_schedule_end(ScheduleEndContext((), (), live_plans))

    def _read(self, stats):
        """Take the two metrics that a router can scrape."""
        _, values = stats.metric_sections()
        self.fill = values[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC][()]
        idle = values.get(CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT, {})
        self.idle += idle.get((), [])
