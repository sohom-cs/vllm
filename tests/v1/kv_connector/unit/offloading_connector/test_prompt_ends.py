# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `retain_prompt_ends_only`: which chunks are held, stored again and
demoted, and when."""

from collections.abc import Callable
from typing import NamedTuple

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockLoadStoreSpec,
    RequestRunner,
    generate_store_output,
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    StoreTrigger,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 4
TRIGGER = StoreTrigger.ON_COMPUTE
WINDOW_BLOCKS = 2
ATTENTION = dict(
    block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
)
WINDOW_LAYERS = {
    "mamba": lambda: mamba_layer(
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    ),
    "sliding_window": lambda: sliding_window_layer(
        **ATTENTION, sliding_window=WINDOW_BLOCKS * BLOCK_SIZE
    ),
}


class Tier(CPUOffloadingManager):
    """A CPU tier behind the mocked worker."""

    def _get_load_store_spec(self, keys, chunks) -> MockLoadStoreSpec:
        return MockLoadStoreSpec(keys)


class Turn(NamedTuple):
    # Window chunks offered to the manager.
    stored: set[OffloadKey]
    # The chunks of each call.
    held: list[set[OffloadKey]]
    demoted: set[OffloadKey]


@pytest.fixture
def make_runner(request_runner) -> Callable[..., RequestRunner]:
    def make_runner(
        layer: str,
        enabled: bool = True,
        offload_prompt_only: bool = True,
        retention_interval: int = 0,
        num_gpu_blocks: int = 200,
    ) -> RequestRunner:
        runner = request_runner(
            block_size=BLOCK_SIZE,
            num_gpu_blocks=num_gpu_blocks,
            async_scheduling=False,
            kv_cache_groups=[
                make_kv_cache_group(["full"], AttentionSpec(**ATTENTION)),
                make_kv_cache_group(["window"], WINDOW_LAYERS[layer]()),
            ],
            retention_interval=retention_interval,
            extra_config_overrides={
                "offload_prompt_only": offload_prompt_only,
                "retain_prompt_ends_only": enabled,
            },
        )
        runner.manager.prepare_store.side_effect = lambda keys, *args, **kwargs: (
            generate_store_output(keys)
        )
        return runner

    return make_runner


@pytest.fixture(params=WINDOW_LAYERS)
def runner(request, make_runner) -> RequestRunner:
    return make_runner(request.param)


def _serve(
    runner: RequestRunner, token_ids: list[int], output: tuple[int, ...] = (0,)
) -> Turn:
    """Run a request to its end."""
    runner.manager.reset_mock()
    runner.new_request(token_ids=token_ids)
    runner._run(decoded_tokens=[*output, EOS_TOKEN_ID], complete_transfers=True)
    return _get_turn(runner)


def _get_turn(runner: RequestRunner) -> Turn:
    stores = runner.manager.prepare_store.call_args_list
    demotions = runner.manager.demote.call_args_list
    return Turn(
        {key for c in stores for key in c.args[0] if get_offload_group_idx(key) == 1},
        [set(c.args[0]) for c in runner.manager.hold.call_args_list],
        {key for c in demotions for key in c.args[0]},
    )


def _get_num_cached_tokens(tier: Tier, request: Request) -> int:
    """Where a next turn could resume from this tier alone."""
    num_blocks = request.num_prompt_tokens // BLOCK_SIZE
    keys = [make_offload_key(h, 0) for h in request.block_hashes[:num_blocks]]
    window = make_offload_key(request.block_hashes[num_blocks - 1], 1)
    resident = [tier.is_evictable(key) is not None for key in (*keys, window)]
    return num_blocks * BLOCK_SIZE if all(resident) else 0


def _fill(tier: Tier) -> None:
    """Store as many new chunks as fit, in one finished request."""
    num_chunks = tier.get_num_available_chunks()
    ctx = ReqContext(req_id="other", session_id=None)
    keys = [make_offload_key(f"other{i}".encode(), 0) for i in range(num_chunks)]
    output = tier.prepare_store(keys, [0] * num_chunks, ctx, trigger=TRIGGER)
    assert output is not None
    tier.complete_store(keys, [0] * num_chunks, ctx, trigger=TRIGGER)
    tier.on_request_finished(ctx)


def _tokens(start: int, num_blocks: int) -> list[int]:
    """Whole blocks of distinct tokens."""
    return list(range(1000 * start, 1000 * start + num_blocks * BLOCK_SIZE))


def test_older_ends_are_demoted_two_turns_later(runner):
    """The last two ends of a conversation stay, for its next turn and a retry."""
    prompt = _tokens(1, 4) + [1]
    turns = []
    for turn in range(2, 6):
        turns.append(_serve(runner, prompt))
        prompt += _tokens(turn, 4)
    first, second, third, fourth = turns

    assert first.stored and second.stored and third.stored
    assert not first.demoted and not second.demoted
    assert third.demoted == first.stored
    assert fourth.demoted == second.stored


def test_next_turn_resumes_after_the_stored_end(runner):
    """The device cache also holds the output of a turn, which the tier skips."""
    prompt, output = _tokens(1, 4) + [1], _tokens(2, 3)[1:]
    first = _serve(runner, prompt, output=tuple(output))
    prompt += [*output, *_tokens(3, 4), 1]
    second = _serve(runner, prompt)
    third = _serve(runner, prompt + _tokens(4, 4))

    assert first.stored and not second.demoted
    assert third.demoted == first.stored


def test_window_moves_by_less_than_its_size(make_runner):
    """Chunks that a kept end still needs stay with it."""
    runner = make_runner("sliding_window")
    prompt = _tokens(1, 4) + [1]
    turns = []
    for turn in range(2, 7):
        turns.append(_serve(runner, prompt))
        prompt += _tokens(turn, 1)

    demoted = [turn.demoted for turn in turns]
    assert demoted[0] == demoted[1] == set()
    # From the third turn on, one more chunk drops out of the last two windows.
    assert [len(keys) for keys in demoted[2:]] == [1, 1, 1]
    assert demoted[2] | demoted[3] == turns[0].stored


def test_resending_a_prompt_demotes_nothing(runner):
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    prompt += _tokens(2, 4)
    _serve(runner, prompt)

    assert not _serve(runner, prompt).demoted
    assert _serve(runner, prompt + _tokens(3, 4)).demoted == first.stored


def test_an_end_with_two_continuations_is_not_demoted(runner):
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    a, b = prompt + _tokens(2, 4), prompt + _tokens(3, 4)
    turns = [
        _serve(runner, tokens)
        for tokens in (a, b, a + _tokens(4, 4), b + _tokens(5, 4))
    ]

    assert first.stored
    assert not any(turn.demoted for turn in turns)


def test_branch_leaves_the_other_end_of_a_turn_alone(runner):
    """A prompt of whole blocks stores two ends, at its last block and before it."""
    prompt = _tokens(1, 4)
    first = _serve(runner, prompt)
    a = _serve(runner, prompt + _tokens(2, 4))
    b = _serve(runner, prompt[:-1] + _tokens(3, 4))

    # Nothing resumed before the last block until `b` did.
    assert a.demoted and a.demoted < first.stored
    assert not b.demoted


def test_shared_prefix_is_not_demoted(runner):
    """The window at the end of a shared system prompt serves other requests."""
    system = _tokens(1, 6)
    _serve(runner, system + _tokens(2, 4) + [1])
    prompt = system + _tokens(3, 4) + [1]
    first = _serve(runner, prompt)
    prompt += _tokens(4, 4)
    _serve(runner, prompt)
    third = _serve(runner, prompt + _tokens(5, 4))

    # The first turn also stored the end of the system prompt.
    assert third.demoted < first.stored
    assert len(first.stored) == 2 * len(third.demoted)


def test_aborted_turn_is_not_tracked(runner):
    prompt = _tokens(1, 4) + [1]
    _serve(runner, prompt)
    prompt += _tokens(2, 4)
    _serve(runner, prompt)

    runner.manager.reset_mock()
    runner.new_request(token_ids=prompt + _tokens(3, 4))
    runner._run(decoded_tokens=[0], complete_transfers=True)
    runner.scheduler.finish_requests(str(runner.req_id), RequestStatus.FINISHED_ABORTED)
    runner._run(decoded_tokens=[], complete_transfers=True)

    aborted = _get_turn(runner)
    assert aborted.stored and not aborted.demoted


def test_disabled_option_demotes_nothing(make_runner):
    runner = make_runner("mamba", enabled=False)
    prompt = _tokens(1, 4) + [1]
    for turn in range(2, 6):
        assert not _serve(runner, prompt).demoted
        prompt += _tokens(turn, 4)


def test_running_turn_holds_the_end_of_its_prompt(runner):
    """Until that is stored, it holds the end that it resumed from."""
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    prompt += _tokens(2, 4)
    second = _serve(runner, prompt)

    assert first.held == [first.stored]
    assert second.held == [first.stored, second.stored]


def test_turn_without_an_end_of_its_own_holds_the_last_one(runner):
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt)
    second = _serve(runner, prompt + [2])

    assert second.held and all(keys == first.stored for keys in second.held)


def test_deepest_end_of_a_prompt_is_held(make_runner):
    """A prompt of whole blocks also stores the state one block before its end."""
    runner = make_runner("mamba")
    prompt = _tokens(1, 4)
    turn = _serve(runner, prompt, output=(0, 0))
    next_turn = _serve(runner, prompt + [0])

    assert len(turn.stored) == 2
    assert len(turn.held) == 1 and turn.held[0] < turn.stored
    assert next_turn.held[0] == turn.held[0]


def test_decoded_chunks_are_not_held(make_runner):
    """The next turn may leave out a part of the output, so its prompt decides."""
    runner = make_runner(
        "sliding_window", offload_prompt_only=False, retention_interval=BLOCK_SIZE
    )
    prompt = _tokens(1, 4) + [1]
    first = _serve(runner, prompt, output=tuple(_tokens(2, 3)))
    second = _serve(runner, prompt[:-1] + [2])

    assert len(first.stored) > 4
    assert second.held[0] == first.held[-1]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("layer", WINDOW_LAYERS)
def test_long_turn_leaves_its_prefix_behind(make_runner, layer, enabled):
    """Other requests replace the whole tier while a turn decodes."""
    runner = make_runner(layer, enabled)
    tier = Tier(num_chunks=10)
    runner.connector_scheduler.manager = tier
    prompt = _tokens(1, 4) + [1]
    runner.new_request(token_ids=prompt)
    request = runner.scheduler.requests[str(runner.req_id)]
    runner._run(decoded_tokens=[0, 0], complete_transfers=True)
    assert _get_num_cached_tokens(tier, request) == 4 * BLOCK_SIZE

    _fill(tier)
    assert _get_num_cached_tokens(tier, request) == 0
    runner._run(decoded_tokens=[0, EOS_TOKEN_ID], complete_transfers=True)

    assert _get_num_cached_tokens(tier, request) == (4 * BLOCK_SIZE if enabled else 0)
    # The turn is over, so its chunks can go like any other.
    _fill(tier)
    assert _get_num_cached_tokens(tier, request) == 0


def test_reused_blocks_are_not_offered_again(make_runner):
    """The next request can take a turn's blocks in the step that offers them."""
    runner = make_runner("mamba", num_gpu_blocks=12)
    get_block_ids = runner.scheduler.kv_cache_manager.get_block_ids
    runner.new_request(token_ids=_tokens(1, 4) + [1])
    first = runner.scheduler.requests[str(runner.req_id)]
    runner._run(decoded_tokens=[0, 0], complete_transfers=True)
    block_ids = get_block_ids(first.request_id)[0]
    keys = [make_offload_key(h, 0) for h in first.block_hashes[:4]]
    runner.new_request(token_ids=_tokens(2, 8) + [1])
    runner.manager.reset_mock()

    # The second request waits for the blocks of the first.
    second_id, reused = str(runner.req_id), set()
    runner._run(
        decoded_tokens=[EOS_TOKEN_ID, 0, EOS_TOKEN_ID],
        complete_transfers=True,
        post_step_fn=lambda: reused.update(*get_block_ids(second_id)),
    )

    offered = {
        key for c in runner.manager.prepare_store.call_args_list for key in c.args[0]
    }
    assert reused.intersection(block_ids[:4])
    assert offered.intersection(keys) == {
        key for key, block_id in zip(keys, block_ids) if block_id not in reused
    }
