# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What two engines publish as KV events while they share one CPU manager.

The manager is shared as #78260 proposes: every request gets a pool-wide ID, a
finished transfer is reported under the engine's own ID, and each on_step_end()
call drains the events of all engines.
"""

from itertools import count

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
_pool_ids = count()


class Engine:
    """The event path of one engine: its requests, its tracker, its stream."""

    def __init__(self, manager: CPUOffloadingManager):
        self.manager = manager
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
        pool_ctx = ReqContext(req_id=f"pool-{next(_pool_ids)}")
        self.manager.on_new_request(pool_ctx)
        keys, positions = [make_offload_key(_hash(hashes[-1]), 0)], [8]
        trigger = StoreTrigger.ON_COMPUTE
        assert self.manager.prepare_store(keys, positions, pool_ctx, trigger=trigger)
        self.step(CompletedTransfer(keys, positions, ReqContext(name), trigger))
        self.manager.on_request_finished(pool_ctx)

    def step(self, *transfers: CompletedTransfer) -> None:
        result = self.manager.on_step_end(StepEndContext(transfers))
        self.published.extend(self.tracker.take_events(result.events))


def test_store_keeps_its_tokens():
    """The tracker finds the tokens and the parent by the engine's request ID."""
    engine = Engine(CPUOffloadingManager(num_chunks=1, enable_events=True))

    engine.store_one_chunk("a", (0, 1))

    (event,) = engine.published
    assert isinstance(event, BlockStored)
    assert (event.token_ids, event.block_size) == (list(range(1, 9)), 4)
    assert event.block_hashes == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]


def test_eviction_reaches_the_stream_of_another_engine():
    """B evicts the chunk that A announced. Only B publishes the removal."""
    manager = CPUOffloadingManager(num_chunks=1, enable_events=True)
    a, b = Engine(manager), Engine(manager)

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
