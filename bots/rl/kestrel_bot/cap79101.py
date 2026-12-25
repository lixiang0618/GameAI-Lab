"""Replay two fixed training streams changing only the learner cutoff."""
import json
from . import train
from .stream_trial import run


def main():
    for age in (8191, 8192, 12287, 12288):
        assert train.finish_reward("open", age, 0, 0)[1] == (age >= 8192)
        assert train.finish_reward("open", age, 0, 0, action_cap=12288) == (
            (-1., True) if age >= 12288 else (0., False))
        assert train.finish_reward("win", age, 0, 0, action_cap=12288) == (train.PAYOFF["win"], True)
    print("CAP_PASS", flush=True)
    for trial, first in ((78301,73), (78601,26)):
        base = train.OUT / f"credit{trial}/span512"
        old = json.loads((base/"audit.json").read_text())
        run(4, extended=True, tether=True, rotate=True, longer=True, late_k=True,
            credit=512, independent_credit=trial==78601, action_cap=12288)
        dest = train.OUT / f"cap79101/{trial}"
        rows = list(map(json.loads, (dest/"metrics.jsonl").read_text().splitlines()))
        hashes = json.loads((dest/"audit.json").read_text())
        assert len(rows) == len(hashes) == 100 and rows[-1]["steps"] == 3569664
        for i, row in enumerate(rows):
            key = f"step{row['steps']}.pt"
            assert all(l["continuation_limit"]==12288 for l in row["lanes"])
            if i <= first:
                assert (hashes[key] == old[key]) == (i < first)
        print("CAP_VERIFIED", trial, flush=True)
    print("CAP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
