"""Audit both archived warning pilots before evaluating frozen policies."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sys


def audit(root, trial=72801):
    for arm in ("ordinary", "warning"):
        folder = root / f"warn{trial}_{arm}"
        assert f"VERIFIED {arm} 3610624" in (root/f"warn{trial}.log").read_text()
        records = list(map(json.loads, (folder/"metrics.jsonl").read_text().splitlines()))
        hashes = json.loads((folder/"audit.json").read_text())
        assert len(records) == len(hashes) == 20
        assert (folder/"latest.pt").read_bytes() == (folder/"step3610624.pt").read_bytes()
        events, results = [], Counter()
        for i, row in enumerate(records):
            assert row["steps"] == 3569664 + (i+1)*2048 and row["block"] == i
            assert row["device"] == "cuda:0" and math.isfinite(row["loss"])
            name = f"step{row['steps']}.pt"
            assert hashlib.sha256((folder/"league"/name).read_bytes()).hexdigest() == hashes[name]
            assert len(row["lanes"]) == len(row["prefixes"]) == 4
            for lane, starts in zip(row["lanes"], row["prefixes"]):
                assert sum(lane['board_steps'].values()) == 512 and lane["reward_mode"] == "control_v1"
                assert lane["reward_nonzero"] == len(lane["completed"])
                parts = lane['completed'] + ([lane] if lane['cut'] else [])
                assert sum(x['segment']['steps'] for x in parts) == 512
                assert all(x['version'] != 'B' for x in parts)
                results.update(lane["outcomes"])
                events.extend(starts)
        assert bool(events) == (arm == "warning")
        print(arm, results, len(events), sum(e["turn"] is not None for e in events),
              sum(e["steps"] for e in events), sum(e["seconds"] for e in events))


if __name__ == "__main__":
    audit(Path("outputs/kestrel/ccnu"), int(sys.argv[1]) if len(sys.argv)>1 else 72801)
