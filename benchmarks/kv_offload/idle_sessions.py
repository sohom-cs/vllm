# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""When should streaming sessions that wait for their user give up their KV cache?

Runs vLLM's Scheduler, OffloadingConnector and CPUOffloadingManager without a model
or a GPU. The sessions need more KV cache than there is. A step takes 10 ms, plus
1 s per 20,000 computed tokens and 1 s per 160,000 tokens copied to or from the CPU
tier (24 GB/s for Qwen3-8B). Copies block the step.

    VLLM_TARGET_DEVICE=cpu PYTHONPATH=. python benchmarks/kv_offload/idle_sessions.py
"""

import argparse
import random
import statistics
from functools import cached_property

import torch

import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as worker_module
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingWorker,
    make_kv_cache_group,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    as_single_stage,
    create_model_runner_output,
    create_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.forward_context import ForwardContext
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_offload.base import OffloadingSpec, StoreTrigger
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

BLOCK, MAX_LEN = 16, 60_000
STEP_S, COMPUTE_TOKENS_PER_S, COPY_TOKENS_PER_S = 0.01, 20_000, 160_000


class InstantSpec(OffloadingSpec):
    """The real CPU tier manager. Copies are counted and end at once."""

    STORE_TRIGGERS_ALLOWED = tuple(StoreTrigger)
    extra_config_keys = OffloadingSpec.extra_config_keys | {"cpu_chunks"}

    @cached_property
    def manager(self) -> CPUOffloadingManager:
        return CPUOffloadingManager(num_chunks=int(self.extra_config["cpu_chunks"]))

    @cached_property
    def worker(self) -> MockOffloadingWorker:
        specs: dict = {}

        class Pointers:
            pass

        def resolve(device_spec, kv_caches):
            self.last_pointers = Pointers()
            specs[id(self.last_pointers)] = device_spec
            return self.last_pointers

        worker_module.resolve_device_pointers = resolve
        return MockOffloadingWorker(specs)

    def get_manager(self, offloading_parent):
        return self.manager

    def get_worker(self, _):
        return self.worker

    def complete(self) -> None:
        self.worker.complete_jobs(set(self.worker.waiting_jobs))
        self.worker.transfer_specs.clear()
        self.worker.completed_jobs.clear()


class Engine:
    def __init__(self, gpu_blocks: int, cpu_chunks: int, **extra_config):
        config = create_vllm_config(
            block_size=BLOCK,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
        )
        config.model_config.max_model_len = MAX_LEN
        config.scheduler_config.max_model_len = MAX_LEN
        config.scheduler_config.async_scheduling = False
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "InstantSpec",
                "spec_module_path": __name__,
                "cpu_chunks": cpu_chunks,
                **extra_config,
            },
        )
        group = make_kv_cache_group(
            ["layer"],
            AttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
        kv_cache_config = as_single_stage(
            KVCacheConfig(
                num_blocks=gpu_blocks,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=group.page_size_bytes * gpu_blocks,
                        layers=["layer"],
                        layer_stride=group.page_size_bytes * gpu_blocks,
                        block_stride=group.page_size_bytes,
                    )
                ],
                kv_cache_groups=[group],
            )
        )
        config.cache_config.num_gpu_blocks = gpu_blocks
        block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, config
        )
        self.scheduler = Scheduler(
            vllm_config=config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(config),
            block_size=block_size,
            hash_block_size=hash_block_size,
        )
        self.connector = OffloadingConnector(
            config, KVConnectorRole.WORKER, kv_cache_config
        )
        connector_worker = self.connector.connector_worker
        connector_worker._kv_caches = None
        connector_worker.worker = connector_worker.spec.get_worker(None)
        self.spec = connector_worker.spec
        self.forward_context = ForwardContext(
            no_compile_layers={}, attn_metadata={}, slot_mapping={}
        )
        init_none_hash(sha256)
        self.hasher = get_request_block_hasher(BLOCK, sha256)
        self.tokens = 0  # sampled so far
        self.computed = self.copied = self.now = 0
        self._count_copies()

    def _count_copies(self) -> None:
        connector = self.scheduler.connector
        manager = connector.connector_scheduler.manager
        after_alloc, prepare_store = (
            connector.update_state_after_alloc,
            manager.prepare_store,
        )

        def count_load(request, blocks, num_external_tokens, *args, **kwargs):
            self.copied += num_external_tokens
            return after_alloc(request, blocks, num_external_tokens, *args, **kwargs)

        def count_store(*args, **kwargs):
            output = prepare_store(*args, **kwargs)
            self.copied += len(output.keys_to_store) * BLOCK if output else 0
            return output

        connector.update_state_after_alloc = count_load
        manager.prepare_store = count_store

    def step(self) -> int:
        copied = self.copied
        output = self.scheduler.schedule()
        connector, metadata = self.connector, output.kv_connector_metadata
        connector.handle_preemptions(metadata)
        connector.bind_connector_metadata(metadata)
        connector.start_load_kv(self.forward_context)
        self.spec.complete()
        connector.wait_for_save()
        done = connector.get_transfer_results(output.finished_req_ids)
        worker_meta = (
            connector.build_connector_worker_meta() or OffloadingWorkerMetadata()
        )
        connector.clear_connector_metadata()
        ran = [
            r
            for r in self.scheduler.running
            if output.num_scheduled_tokens.get(r.request_id)
        ]
        sampled: list[list[int]] = []
        for request in ran:
            if request.num_computed_tokens >= request.num_tokens:
                self.tokens += 1
                sampled.append([1000 + self.tokens % 50_000])
            else:
                sampled.append([])
        model_output = create_model_runner_output(
            reqs=ran,
            finished_sending=done.finished_sending,
            finished_recving=done.finished_recving,
            invalid_block_ids=set(),
            token_id=0,
            kv_connector_worker_meta=worker_meta,
            failed_recving=done.failed_recving,
        )
        model_output.sampled_token_ids = sampled
        self.scheduler.update_from_output(output, model_output)
        num_tokens = sum(output.num_scheduled_tokens.values())
        self.computed += num_tokens
        self.now += STEP_S + num_tokens / COMPUTE_TOKENS_PER_S
        self.now += (self.copied - copied) / COPY_TOKENS_PER_S
        return num_tokens


def replay(rule: str, tier: bool, share: float, seed: int, args) -> dict | None:
    rng = random.Random(seed)
    turn = args.input + args.output
    kv_tokens = args.sessions * (args.first + args.turns * turn)
    engine = Engine(
        int(kv_tokens * share) // BLOCK + 1,
        2 * kv_tokens // BLOCK if tier else 1,
        **({"store_trigger": args.store_trigger} if args.store_trigger else {}),
    )
    if not tier:
        engine._count_copies = None
        engine.scheduler.connector.connector_scheduler.manager.prepare_store = (
            lambda *args, **kwargs: None
        )
    scheduler = engine.scheduler
    if rule == "never":
        scheduler._evict_idle_sessions = lambda *args: None
    OffloadingConnector.restores_released_requests = property(
        lambda self: rule == "blocked"
    )

    num_prompts = 0

    def add(session: str, num_tokens: int) -> None:
        nonlocal num_prompts
        num_prompts += 1
        params = SamplingParams(max_tokens=args.output, ignore_eos=True)
        params.update_from_generation_config({}, EOS_TOKEN_ID)
        scheduler.add_request(
            Request(
                request_id=session,
                prompt_token_ids=[
                    (num_prompts * 7919 + i * 31) % 50_000 + 100
                    for i in range(num_tokens)
                ],
                sampling_params=params,
                pooling_params=None,
                block_hasher=engine.hasher,
                resumable=True,
            )
        )

    think = {
        f"s{i}": (rng.uniform(0, args.think), 0) for i in range(args.sessions)
    }  # session -> next input at, turn
    busy: dict[str, tuple[float, int]] = {}
    latencies, needed, idle_steps = [], 0, 0
    while think or busy:
        for session, (at, num) in list(think.items()):
            if at <= engine.now:
                num_input = args.input if num else args.first
                add(session, num_input)
                needed += num_input + args.output
                busy[session] = (engine.now, num)
                del think[session]
        idle_steps = 0 if engine.step() else idle_steps + 1
        for session, (start, num) in list(busy.items()):
            status = scheduler.requests[session].status
            if status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                latencies.append(engine.now - start)
                del busy[session]
                if num + 1 < args.turns:
                    wait = rng.expovariate(1 / args.think)
                    think[session] = (engine.now + wait, num + 1)
        if not busy and think:
            engine.now = max(engine.now, min(at for at, _ in think.values()))
        if idle_steps > 200:
            return None
    latencies.sort()
    return {
        "computed": engine.computed / needed,
        "copied": engine.copied / needed,
        "p50": statistics.median(latencies),
        "p95": latencies[int(0.95 * len(latencies))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=24)
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--first", type=int, default=2000, help="first prompt")
    parser.add_argument("--input", type=int, default=400, help="later inputs")
    parser.add_argument("--output", type=int, default=100)
    parser.add_argument("--think", type=float, default=4.0, help="mean seconds")
    parser.add_argument("--share", type=float, nargs="+", default=[0.33, 0.5])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--store-trigger", default="")
    args = parser.parse_args()
    print("| KV cache | Idle sessions go | CPU tier | Computed | p50 | p95 |")
    print("|---|---|---|---|---|---|")
    for share in args.share:
        for rule, tier in (
            ("never", False),
            ("stuck", False),
            ("blocked", False),
            ("stuck", True),
            ("blocked", True),
        ):
            runs = [replay(rule, tier, share, seed, args) for seed in range(args.seeds)]
            row = f"| {share:.0%} | {rule} | {'yes' if tier else 'no'} | "
            if None in runs:
                print(row + "hangs | | |", flush=True)
                continue
            mean = {k: statistics.mean(run[k] for run in runs) for k in runs[0]}
            print(
                row + f"{mean['computed']:.2f}x | {mean['p50']:.1f} s | "
                f"{mean['p95']:.1f} s |",
                flush=True,
            )


if __name__ == "__main__":
    main()
