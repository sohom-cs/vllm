# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Which streaming sessions the scheduler evicts for a request without KV blocks."""

import pytest

from tests.v1.core.utils import create_scheduler
from tests.v1.kv_connector.unit.utils import MockKVConfig, MockKVConnector
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 4


def _request(
    request_id: str, num_tokens: int, max_tokens: int, resumable: bool = False
) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(1, num_tokens + 1)),
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        resumable=resumable,
    )


def _step(scheduler: Scheduler) -> set[str]:
    output = scheduler.schedule()
    request_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=request_ids,
            sampled_token_ids=[[7] for _ in request_ids],
            logprobs=None,
            prompt_logprobs_dict=dict.fromkeys(request_ids),
            pooler_output=[],
        ),
    )
    return set(output.preempted_req_ids or ())


@pytest.mark.parametrize("restorable", [False, True])
def test_idle_session_makes_room_while_others_run(monkeypatch, restorable):
    """A request runs, a session waits for its user, and a new request doesn't fit.
    The session goes only if the connector can bring its KV back."""
    monkeypatch.setattr(MockKVConnector, "restores_released_requests", restorable)
    scheduler = create_scheduler(
        num_blocks=9,  # Block 0 is the null block.
        block_size=BLOCK_SIZE,
        max_model_len=64,
        use_kv_connector=MockKVConfig(),
        skip_tokenizer_init=True,
    )
    session = _request("session", 4 * BLOCK_SIZE - 1, 1, resumable=True)
    scheduler.add_request(session)
    _step(scheduler)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    running = _request("running", BLOCK_SIZE, 8)
    scheduler.add_request(running)
    _step(scheduler)
    blocked = _request("blocked", 5 * BLOCK_SIZE, 1)
    scheduler.add_request(blocked)

    evicted = _step(scheduler)
    assert evicted == ({"session"} if restorable else set())
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert (session.num_computed_tokens == 0) == restorable

    _step(scheduler)
    assert blocked.is_finished() == restorable
    assert not running.is_finished()


def test_stuck_scheduler_evicts_without_a_connector():
    """With nothing running, no step would free a block, so a session goes even if
    it has to be computed again."""
    scheduler = create_scheduler(
        num_blocks=5,
        block_size=BLOCK_SIZE,
        max_model_len=64,
        skip_tokenizer_init=True,
    )
    session = _request("session", 4 * BLOCK_SIZE - 1, 1, resumable=True)
    scheduler.add_request(session)
    _step(scheduler)
    blocked = _request("blocked", 2 * BLOCK_SIZE, 1)
    scheduler.add_request(blocked)

    assert _step(scheduler) == {"session"}
    _step(scheduler)
    assert blocked.is_finished()

    # The session goes on with its next input.
    scheduler.add_request(_request("session", 1, 1, resumable=True))
    _step(scheduler)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 4 * BLOCK_SIZE
