# Where is a session's KV when its next turn arrives?

An agent sends a turn, waits for a tool or a person, and comes back with the same prompt plus a little more. By then its KV is still on the GPU, or in CPU memory, or only in storage, or gone. This replay sends recorded coding sessions through vLLM's CPU offloading tier with a storage tier behind it and counts which one it was. It needs no GPU and no model.

It answers what `cpu.retain`, `cpu.release` and `cpu.invalidate` do for such sessions, and when it pays to drop a waiting session from CPU memory.

## Run it

```bash
curl -LO https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz
python replay.py syfi_coding_trace.jsonl.gz --pressure 0.5 1 2 3 > drops.jsonl
python report.py drops.jsonl
python -m pytest .
```

Ten draws of all arms take about four minutes per value of `--pressure` on one CPU core, plus a minute to read the trace. `--engine` is much slower.

## What runs

| Part | What it is |
| --- | --- |
| CPU tier, leases, promotions, storage writes | `engine.py`: vLLM's `TieringOffloadingManager` over its CPU tier, with the calls that the offloading connector makes for a request. Storage is `ExampleSecondaryTierManager`, which gets every chunk when the CPU tier stores it. |
| The same, faster | `Model` in `replay.py`: plain Python, used unless `--engine` is given. `test_replay.py` runs all arms through both and compares every count. |
| GPU prefix cache | An LRU of chunks. |
| Router | Reads the tier's metrics every 15 seconds. `cpu.retain` rides on the turn; a drop is `cpu.invalidate` for the session's lease right after it. On main that needs a request of its own, because hints travel on requests. |
| Clock | The trace's. Leases and idle times run on it too. |

A chunk is 2,048 tokens. A chunk that leaves the CPU tier stays in storage, so with unlimited storage nothing is computed twice and the cost of an arm is what it reads back.

**Load.** A draw picks random stretches of recorded work and replays them at the same time, as [llm-d.github.io#568](https://github.com/llm-d/llm-d.github.io/pull/568) does. Each copy has its own text. The axis is parked KV over the CPU tier: the KV of sessions that wait and will come back, averaged over the counted time, divided by the size of the tier. Each draw keeps its sessions and gets a tier of the size that gives the wanted ratio (`--pressure`). More sessions on the same machine are the same thing.

## Traces

- [TraceLab](https://github.com/uw-syfi/TraceLab) v0.0.2 (CC BY 4.0): 642,000 rounds of Claude Code and Codex from 52 developers, with start and end times, and it says which turns end in a tool call. It has token counts and no text. As in the benchmark of inference-perf, a round shares the whole prompt of the round before it unless the prompt got shorter; then it shares what the provider had cached.
- [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces) `conversation` and `toolagent` also work. They have no end times and do not say how a turn ends.

## Results

TraceLab, ten draws. The numbers are prompt tokens read from storage, in percent of all prompt tokens. The columns are the KV of waiting sessions over the size of the CPU tier.

A CPU tier of 12 times the GPU cache, as in [llm-d-router#5330](https://github.com/llm-d/llm-d-router/issues/5330):

| Arm | 0.5 | 1 | 1.5 | 2 | 3 |
| --- | --- | --- | --- | --- | --- |
| No hints (LRU) | 0.3 | 5.6 | 11.1 | 17.3 | 31.6 |
| Lease on every turn, 5 min | 0.4 | 6.4 | 12.9 | 18.7 | 30.3 |
| Lease on every turn, dropped when the session ends | 0.0 | 5.0 | 11.0 | 17.3 | 29.5 |
| Dropped after every turn while the tier is over 90% full | 17.8 | 33.5 | 38.4 | 45.2 | 54.2 |
| Dropped before a pause of more than 60 s | 12.3 | 12.3 | 12.7 | 15.2 | 25.3 |
| The same, only if the tier evicts sooner than that | 1.7 | 5.1 | 10.4 | 15.1 | 26.4 |
| Dropped if the tier evicts sooner than the session's median pause | 3.0 | 8.5 | 13.9 | 19.7 | 32.3 |

- The fill level says nothing about pressure. An LRU tier fills up once and stays full, so the gate at 90% is open at every load.
- Dropping a waiting session pays from about 1.5 times the tier, if the length of the pause is known. Guessed from the session's past, it does not.
- On main, a lease on every turn costs more reads than no hint up to twice the tier. `cpu.retain` takes effect when the turn ends, so until then the new chunks of the turn have no lease and go first.

A CPU tier of 1.2 times the GPU cache, with one unrelated prompt of 60,000 tokens for every four turns, as in [llm-d.github.io#568](https://github.com/llm-d/llm-d.github.io/pull/568) (in brackets: without these prompts):

| Arm | 0.5 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| No hints (LRU) | 2.9 (0.3) | 8.1 (5.6) | 17.0 (15.3) | 26.2 (25.6) |
| Lease on every turn, 5 min | 2.8 (0.4) | 4.6 (4.8) | 13.0 (13.2) | 20.4 (21.2) |
| Lease on every turn, 15 min | 0.8 (0.5) | 4.5 (5.0) | 13.5 (13.6) | 20.9 (21.4) |
| Lease on every turn, 60 min | 0.4 (0.3) | 4.7 (5.1) | 13.3 (13.7) | 20.9 (21.5) |
| Lease on every turn, dropped when the session ends | 0.1 (0.0) | 3.7 (4.2) | 12.8 (13.2) | 20.5 (21.1) |

### When storage is full

With `--storage 4` the storage tier holds four times the CPU tier, and files are deleted as [llm-d's PVC evictor](https://github.com/llm-d/llm-d-kv-cache/tree/main/kv_connectors/pvc_evictor) does it: from 85% down to 70%, in the order in which its crawlers find them, and no file that was read or stored in the last hour. `--oldest-first` is exact LRU. `--bands` is the queue of the [age-band branch](https://github.com/guygir/llm-d-kv-cache-manager/tree/codex/age-banded-candidates): crawlers fill it, and the deleter takes the oldest band first.

```bash
python replay.py syfi_coding_trace.jsonl.gz --arms LRU --storage 4 --renew 10 --hours 7 --warm-up 1 \
    --bands 60 90 120 180 240 360 --queue 0.01 --swap > evictor.jsonl
python report.py --evictor evictor.jsonl
```

Prompt tokens computed again, in percent, by the share of all files that the queue holds:

| Order | 1% | 10% | 30% | All |
| --- | --- | --- | --- | --- |
| Bands at 1 min, 5 min, 1 h and 1 day (the default) | 0.46 | 0.45 | 0.34 | 0.32 |
| Bands at 1, 1.5, 2, 3, 4 and 6 h | 0.45 | 0.33 | 0.29 | 0.28 |
| The same with `--swap` | 0.28 | 0.28 | 0.27 | 0.28 |

Without a queue it is 0.46, and 0.23 with the oldest files first.

- A file can be deleted after one hour, so with the default bands nearly all candidates are in the same one.
- The order of discovery says nothing about age. A queue that is small against the number of files fills up with whatever comes first.
- With `--swap` the crawlers go on when the queue is full, and an older file replaces one of the youngest. Here they look at ten files for each one that is deleted. With one file (`--scan 1`) the two values are 0.46 and 0.40.

### The engines of llm-d.github.io#568

3.3 million tokens in GPU memory, 4.0 million in CPU memory, no storage. 40, 50 and 60 developers on one engine are the 240, 300 and 360 on six in the post. Twenty draws, a lease of 10 minutes on every turn. First number: prompt tokens computed again, second: all computed prompt tokens, both against LRU.

```bash
python replay.py syfi_coding_trace.jsonl.gz --cpu-tokens 4.0e6 --cpu-over-gpu 1.2 --storage 0 --draws 20 \
  --developers 50 --background 0.25 --arms LRU "lease on every turn, 10 min" > leases.jsonl
```

| One-off prompts per turn | 40 developers | 50 | 60 |
| --- | ---: | ---: | ---: |
| 0 | -7%, -6% | -10%, -9% | -14%, -12% |
| 1/8 | -21%, -13% | -20%, -13% | -21%, -15% |
| 1/4 | -28%, -15% | -27%, -16% | -27%, -16% |
| 1/2 | -39%, -16% | -36%, -17% | -34%, -17% |
| 1 | -47%, -15% | -44%, -16% | -42%, -16% |

With more one-off prompts a lease saves more, but the tokens that nobody can save grow too.

Pauses times a factor (`--pauses TOOL ANSWER`), 50 developers, one one-off prompt per four turns. The columns with a lease are prompt tokens computed again against LRU.

| Pauses | LRU, share of prompt tokens computed again | 5 min | 10 min | 30 min | 60 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| As recorded | 14% | -29% | -27% | -27% | -27% |
| After an answer x 0.25 | 7% | -46% | -46% | -45% | -45% |
| After an answer x 4 | 9% | -28% | -30% | -30% | -29% |
| After a tool call x 30 | 25% | -19% | -19% | -17% | -17% |
| After a tool call x 300 | 27% | -16% | -20% | -19% | -18% |

## Not modeled

- No speed: turns start and end when they did in the recording. The replay counts chunks, it does not know seconds or throughput, and a slow engine would change the pauses.
- Transfers take no time, so a read from storage never comes too late.
- One engine. Nothing is routed.
- The GPU cache does not pin the blocks of running turns.
