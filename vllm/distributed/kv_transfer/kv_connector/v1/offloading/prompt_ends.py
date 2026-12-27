# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)

# Stored chunks to remember. The oldest are forgotten first, and the eviction
# policy alone decides about them.
_MAX_TRACKED_CHUNKS = 64_000


@dataclass(slots=True)
class _Turn:
    """The window chunks, with their positions, that one request leaves behind."""

    # Those it stored for its continuation.
    stored: dict[OffloadKey, int]
    # Those that a retry of the request needs to resume where it did.
    fallback: dict[OffloadKey, int] = field(default_factory=dict)
    # The turn that the fallback comes from.
    previous: "_Turn | None" = None
    num_continuations: int = 0


class PromptEnds:
    """Finds the window chunks that the next turn of a conversation needs, and
    those that no later turn does.

    A sliding-window or recurrent group is read only right before the position
    where a request resumes. The next turn resumes where the last one ended, so
    a running request holds the window chunks at the end of its prompt: it has
    freed their device blocks and could not store them again. The window chunks
    of older turns only take up room. Those of the last turn but one are kept
    for a retry or an edited message. An end that two requests continued is a
    shared prefix and is left to the eviction policy.
    """

    def __init__(self, config: SchedulerOffloadConfig):
        self._tokens_per_hash = config.tokens_per_hash
        self._window_groups = {
            group.group_idx: group
            for group in config.kv_group_configs
            if group.sliding_window_size_in_chunks is not None
        }
        # Block hash at the end of a stored chunk -> its turn, oldest first.
        self._turns: OrderedDict[bytes, _Turn] = OrderedDict()

    def on_chunks_offered(
        self,
        req_status: RequestOffloadState,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
    ) -> None:
        """Record the window chunks of a store that the manager accepted."""
        for key, position in zip(keys, positions):
            if get_offload_group_idx(key) in self._window_groups:
                req_status.window_chunks[key] = position

    def get_resumed_chunks(self, req_status: RequestOffloadState) -> list[OffloadKey]:
        """The chunks that the request resumed from, and that the next turn
        needs if the request stores none of its own."""
        end, previous = self._find_previous(req_status)
        if previous is None:
            return []
        return list(self._get_needed(previous.fallback | previous.stored, end))

    def get_prompt_end_chunks(
        self, req_status: RequestOffloadState, stored_keys: Sequence[OffloadKey]
    ) -> list[OffloadKey]:
        """The chunks that a request needs to resume at the end of this prompt.

        Empty if none of the `stored_keys`, which a store has just completed,
        is among them, or if a group has no chunk there.
        """
        prompt_end = req_status.num_offloadable_tokens(req_status.req.num_prompt_tokens)
        chunks = {
            key: position
            for key, position in req_status.window_chunks.items()
            if position <= prompt_end
        }
        if chunks.keys().isdisjoint(stored_keys):
            return []
        needed = self._get_needed(chunks, max(chunks.values()))
        groups = {get_offload_group_idx(key) for key in needed}
        if needed.keys().isdisjoint(stored_keys) or len(groups) < len(
            self._window_groups
        ):
            return []
        return list(needed)

    def on_request_finished(self, req_status: RequestOffloadState) -> list[OffloadKey]:
        """Track what the request stored, and return the chunks it superseded."""
        request = req_status.req
        if not req_status.has_completed:
            return []

        end, previous = self._find_previous(req_status)
        # Other requests resume at the end of a shared prefix, so the chunks up
        # to there are not the request's own.
        start = max(end, request.shared_prefix_boundary)
        stored = {
            key: position
            for key, position in req_status.window_chunks.items()
            if position > start
        }
        if not stored:
            return []

        turn = _Turn(stored)
        superseded: list[OffloadKey] = []
        if previous is not None:
            previous.num_continuations += 1
            kept = previous.stored
            if (
                previous.previous is not None
                and previous.previous.num_continuations == 1
            ):
                kept = previous.fallback | kept
            turn.fallback = self._get_needed(kept, end)
            turn.previous = previous
            if previous.num_continuations == 1:
                superseded = [
                    key
                    for key in kept
                    if key not in turn.fallback and key not in stored
                ]
                previous.previous = None

        for key in stored:
            block_hash = get_offload_block_hash(key)
            self._turns[block_hash] = turn
            self._turns.move_to_end(block_hash)
        while len(self._turns) > _MAX_TRACKED_CHUNKS:
            self._turns.popitem(last=False)
        return superseded

    def _find_previous(
        self, req_status: RequestOffloadState
    ) -> tuple[int, _Turn | None]:
        """The last tracked position up to where the request resumed, and its turn.

        The request can resume later than that: the device cache also holds the
        output of the turn before.
        """
        block_hashes = req_status.req.block_hashes
        num_hashes = (req_status.resumed_at or 0) // self._tokens_per_hash
        for idx in range(num_hashes - 1, -1, -1):
            turn = self._turns.get(block_hashes[idx])
            if turn is not None:
                return (idx + 1) * self._tokens_per_hash, turn
        return 0, None

    def _get_needed(
        self, chunks: dict[OffloadKey, int], end: int
    ) -> dict[OffloadKey, int]:
        """The chunks among these that a request needs to resume at `end`."""
        needed: dict[OffloadKey, int] = {}
        for key, position in chunks.items():
            group = self._window_groups[get_offload_group_idx(key)]
            window = group.load_window_size_in_chunks(end)
            assert window is not None
            first_chunk = cdiv(end, group.tokens_per_chunk) - window
            if position <= end and position > first_chunk * group.tokens_per_chunk:
                needed[key] = position
        return needed
