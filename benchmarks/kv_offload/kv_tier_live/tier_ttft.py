# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What is a prefix hit on each tier worth?

Time to first token of the same prompts with the prefix nowhere, on the GPU, only in CPU
memory, and only on local NVMe, by prefix length and number of requests sent together.

    python tier_ttft.py --model M --kv-bytes 57344 --fs-root /nvme/fs_tier \\
        --out tiers.json
"""

import argparse
import asyncio
import json
import os
import random
import shutil
import time

import engine as E

CELLS = [
    (n, c, r) for n in (2048, 8192, 16_384) for c, r in ((1, 8), (4, 3), (8, 2))
] + [(31_744, 1, 4)]
STATES = ("miss", "gpu", "cpu", "nvme")


async def main(a):
    batch_bytes = max(n * c for n, c, _ in CELLS) * a.kv_bytes
    assert os.path.basename(a.fs_root) == "fs_tier", "this folder is emptied"
    shutil.rmtree(a.fs_root, ignore_errors=True)
    os.makedirs(a.fs_root)
    llm = E.start(
        a.model,
        extra={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": int(batch_bytes * 1.3),
            "secondary_tiers": [{"type": "fs", "root_dir": a.fs_root}],
        },
    )
    rng, count = random.Random(3), 0
    draw = lambda k: rng.choices(range(1000, 100_000), k=k)

    async def send(prefixes):
        nonlocal count
        count += 1
        return await asyncio.gather(
            *(
                E.ask(llm, f"r{count}-{i}", p + draw(33), 1)
                for i, p in enumerate(prefixes)
            )
        )

    async def settle(tokens):
        """Let the copies to CPU memory and to the files finish. Small requests keep the
        engine stepping."""
        await E.sleep(0.5 + tokens * a.kv_bytes / 1e9)
        for _ in range(3):
            await send([draw(80)])
            await E.sleep(0.2)

    async def reset(tiers):
        for _ in range(100):
            if await llm.reset_prefix_cache(reset_connector=tiers):
                return
            await send([draw(80)])
            await E.sleep(0.2)
        raise RuntimeError("the prefix cache did not reset")

    def forget_pages():
        for folder, _, names in os.walk(a.fs_root):
            for name in names:
                try:
                    fd = os.open(os.path.join(folder, name), os.O_RDONLY)
                except FileNotFoundError:
                    continue
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)

    for _ in range(3):
        await send([draw(4096)])
    rows = []
    for n, c, repeats in CELLS:
        for repeat in range(repeats):
            prefixes = [draw(n) for _ in range(c)]
            for state in STATES:
                if state in ("cpu", "nvme"):
                    await reset(tiers=state == "nvme")
                if state == "nvme":
                    forget_pages()
                before = E.metrics()
                answers = await send(prefixes)
                after = E.metrics()
                rows.append(
                    dict(
                        prefix=n,
                        together=c,
                        repeat=repeat,
                        state=state,
                        ttft=[x[0] for x in answers],
                        cached=[x[2] for x in answers],
                        moved={
                            k: after[k] - before.get(k, 0)
                            for k in after
                            if "bytes" in k or "load_time" in k or "read_time" in k
                        },
                    )
                )
                await settle(n * c if state == "miss" else 0)
            await reset(tiers=True)
            for entry in os.scandir(
                a.fs_root
            ):  # the file tier has no eviction; keep its configuration file
                for folder, _, names in os.walk(entry.path):
                    for name in names:
                        if not name.endswith(".json"):
                            os.unlink(os.path.join(folder, name))
    llm.shutdown()
    return dict(model=a.model, kv_bytes=a.kv_bytes, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--kv-bytes", type=int, required=True)
    p.add_argument("--fs-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    begin = time.time()
    result = asyncio.run(main(a))
    with open(a.out, "w") as f:
        json.dump(result, f)
    print(
        "cells",
        len(CELLS),
        "rows",
        len(result["rows"]),
        "seconds",
        round(time.time() - begin),
    )
