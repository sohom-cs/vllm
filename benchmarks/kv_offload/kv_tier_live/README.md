# Live runs of the KV tiers

Four small drivers for `AsyncLLM` with the `OffloadingConnector`. They answer questions that a replay without a GPU cannot: what time a hit in CPU memory or in storage saves, and what happens while the engine is busy. The replay without a GPU is on the branch [kv-tier-replay](https://github.com/sohom-cs/vllm/tree/kv-tier-replay).

| Script | Question |
| --- | --- |
| `tier_ttft.py` | How long does the first token take when the prefix is nowhere, on the GPU, only in CPU memory, or only on NVMe? |
| `live_replay.py` | Do `cpu.retain`, `cpu.release` and `cpu.invalidate` help under a real load? It sends a part of the Mooncake conversation trace at its own arrival times. |
| `late_kv.py` | How late does KV arrive that was asked for ahead of time, with 0, 32 and 128 requests waiting? It compares a `max_tokens=1` warm-up with `cpu.prefetch` (#70499). |

`engine.py` holds what they share. The drivers call the engine directly, because `kv_hints` has no HTTP field yet. One GPU with 48 GB, 64 GB of `/dev/shm` and a local NVMe disk are enough for Qwen2.5-7B.

```bash
python tier_ttft.py --model Qwen/Qwen2.5-7B-Instruct --kv-bytes 57344 --fs-root /nvme/fs_tier --out tiers.json

python live_replay.py --arm none --model Qwen/Qwen2.5-7B-Instruct --high 0.4 \
    --trace conversation_trace.jsonl --out none.json

python late_kv.py --prepare --model Qwen/Qwen2.5-7B-Instruct --fs-root /nvme/fs_tier --out prepared.json
python late_kv.py --arms nothing warm-up prefetch --model Qwen/Qwen2.5-7B-Instruct \
    --fs-root /nvme/fs_tier --out late.json
```

The folder given as `--fs-root` must be called `fs_tier`; the scripts empty it. The arm `prefetch` needs a build with #70499.

`DRY=1` replaces the engine with a stand-in that has two LRU caches, a queue and no GPU. It checks the drivers and says nothing about vLLM.
