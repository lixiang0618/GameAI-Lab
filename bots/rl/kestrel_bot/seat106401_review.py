"""Offline audit of the D349 training archive. Run with --control before training."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import sys

ROOT = Path("outputs/kestrel/ccnu")
OLD = "step3241984.pt"


def verify(rows, balanced, offset=200000):
    budgets = [Counter() for _ in range(4)]
    carry = [None]*4
    exposure = Counter()
    results = Counter()
    steps = 3323904
    assert len(rows) == 100
    for block, row in enumerate(rows):
        n = 512 if block < 80 else 1024
        steps += 4*n
        assert (row["block"], row["steps"], row["horizon"], row["seed_offset"]) == (block, steps, n, offset)
        assert row["device"] == "cuda:0" and math.isfinite(row["loss"])
        assert len(row["lanes"]) == 4
        for i, lane in enumerate(row["lanes"]):
            assert lane["continuation_limit"] == 8192 and lane["reward_mode"] == "control_v1"
            done = lane["completed"]
            assert lane["reward_nonzero"] == len(done)
            assert lane["reward_sum"] == sum(dict(win=2, loss=-2, open=-1)[g["result"]] for g in done)
            used = 0
            for g in done + ([lane] if lane["retained"] else []):
                seat, version = g["seat"], g["version"]
                length = g["segment"]["steps"]
                used += length
                age = 0
                if carry[i]:
                    old_seat, old_version, age = carry[i]
                    assert (seat, version) == (old_seat, old_version)
                elif balanced and version == OLD:
                    assert seat == min((1+i%2, 2-i%2), key=budgets[i].__getitem__), (block, i)
                assert age + length == g["age"] <= 8192
                carry[i] = None
                if version == OLD:
                    exposure[seat] += length
                if g is lane:
                    carry[i] = seat, version, g["age"]
                elif version == OLD:
                    budgets[i][seat] += g["age"]
                    results[seat, g["result"]] += 1
            assert used == n
    return exposure, results


def audit(control, hq=False, replicate=False):
    folder = ROOT/("credit78601" if control else "seat106401")/"span512"
    if hq:
        folder = ROOT/('hq108101' if replicate else 'hq107701')/'span512'
    rows = list(map(json.loads, (folder/"metrics.jsonl").read_text().splitlines()))
    assert not replicate or hq
    print(verify(rows, not (control or hq), 0 if replicate else 200000))
    if hq:
        assert not control
        assert all(math.isfinite(r["hq_norm"]) and r["hq_norm"]>0 for r in rows)
        print("occupied",sum(r["hq_occupied"] for r in rows), "blocks",
              sum(r["hq_occupied"]>0 for r in rows), "norm", rows[-1]["hq_norm"])
        print(Counter((g["reason"],g["result"]) for r in rows for lane in r["lanes"] for g in lane["completed"]))
    if control:
        try:
            verify(rows, True)
        except AssertionError as err:
            print("Rejected random seats", err)
        else:
            raise ValueError("Negative control unexpectedly passed")
    hashes = {}
    for i, row in enumerate(rows, 1):
        step = row["steps"]
        key = f"step{step}.pt"
        hashes[key] = sha256((folder/"league"/key).read_bytes()).hexdigest()
        assert len(bytes.fromhex(row["digest"])) == 32  # rollout, not policy
        if i % 20 == 0:
            assert json.loads((folder/f"audit{step}.json").read_text()) == hashes
            assert (folder/key).stat().st_size > 0
    assert json.loads((folder/"audit.json").read_text()) == hashes
    assert (folder/key).read_bytes() == (folder/"latest.pt").read_bytes()
    print("Final checkpoint", sha256((folder/key).read_bytes()).hexdigest())


if __name__ == "__main__":
    audit("--control" in sys.argv, "--hq" in sys.argv, "--replicate" in sys.argv)
