# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What two engines publish as KV events while they share one CPU manager.

The manager is shared as #78260 proposes: every request gets a pool-wide ID,
and each on_step_end() call drains the events of all engines.
"""

from collections.abc import Iterator
from itertools import count

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_events import (
    _group_config,
    _hash,
    _request,
    _tracker,
    _wire_hash,
)
from vllm.distributed.kv_events import BlockRemoved, BlockStored, KVCacheEvent
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

GROUP = _group_config(block_size=4, blocks_per_chunk=2)


class Engine:
    """The event path of one engine: its requests, its tracker, its stream."""

    def __init__(self, manager: CPUOffloadingManager, pool_ids: Iterator[int] | None):
        self.manager = manager
        self.pool_ids = pool_ids
        self.tracker = _tracker()
        self.published: list[KVCacheEvent] = []

    def store_one_chunk(self, name: str, hashes: tuple[int, int]) -> None:
        """Compute a prompt of one chunk and store it in the CPU cache."""
        req = _request(
            block_hashes=[_hash(i) for i in hashes], token_count=8, req_id=name
        )
        req.resumable = False
        req.kv_transfer_params = None
        self.tracker.on_new_request(req, (GROUP,))
        ctx = ReqContext(
            req_id=name if self.pool_ids is None else str(next(self.pool_ids))
        )
        self.manager.on_new_request(ctx)
        keys, positions = [make_offload_key(_hash(hashes[-1]), 0)], [8]
        trigger = StoreTrigger.ON_COMPUTE
        assert self.manager.prepare_store(keys, positions, ctx, trigger=trigger)
        self.step(CompletedTransfer(keys, positions, ctx, trigger))
        self.manager.on_request_finished(ctx)

    def step(self, *transfers: CompletedTransfer) -> None:
        result = self.manager.on_step_end(StepEndContext(transfers))
        self.published.extend(self.tracker.take_events(result.events))


@pytest.mark.parametrize("pool_wide_ids", [False, True])
def test_store_loses_its_tokens_under_a_pool_wide_request_id(pool_wide_ids: bool):
    """The tracker finds the tokens and the parent by the engine's request ID."""
    manager = CPUOffloadingManager(num_chunks=1, enable_events=True)
    engine = Engine(manager, count() if pool_wide_ids else None)

    engine.store_one_chunk("a", (0, 1))

    (event,) = engine.published
    assert isinstance(event, BlockStored)
    if pool_wide_ids:
        assert (event.token_ids, event.block_size) == ([], 0)
        assert event.block_hashes == [_wire_hash(_hash(1))]
    else:
        assert (event.token_ids, event.block_size) == (list(range(1, 9)), 4)
        assert event.block_hashes == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]


def test_eviction_reaches_the_stream_of_another_engine():
    """B evicts the chunk that A announced. Only B publishes the removal."""
    manager = CPUOffloadingManager(num_chunks=1, enable_events=True)
    a, b = Engine(manager, None), Engine(manager, None)

    a.store_one_chunk("a", (0, 1))
    b.store_one_chunk("b", (2, 3))
    a.step()

    # A never takes back what it announced, and it keeps the payload.
    assert [type(event) for event in a.published] == [BlockStored]
    assert len(a.tracker._pending_event_metadata) == 1
    # B has no payload for the chunk, so it names one of the two blocks.
    removed, stored = b.published
    assert isinstance(removed, BlockRemoved)
    assert removed.block_hashes == [_wire_hash(_hash(1))]
    assert isinstance(stored, BlockStored)
    assert stored.block_hashes == [_wire_hash(_hash(2)), _wire_hash(_hash(3))]
