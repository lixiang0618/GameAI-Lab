"""Measure direct terminal-reward coefficients in pre-normalization truncated GAE."""
from pathlib import Path
import json

for arm in ("long65401","pair77801","mixk70001","pair77501"):
    root = Path("outputs/kestrel/ccnu")/arm/"batch2048"
    rows = [json.loads(x) for x in (root/"metrics.jsonl").read_text().splitlines()]
    assert len(rows)==120
    for lo,hi in ((0,80),(80,120)):
        total = direct = starts = finished = budgets = 0
        weight = 0.
        for row in rows[lo:hi]:
            for lane in row["lanes"]:
                assert lane["gae_lambda"]==.995 and lane["reward_mode"]=="control_v1"
                assert lane["reward_nonzero"]==len(lane["completed"])
                n = lane["segment"]["steps"] if lane["cut"] else 0
                for game in lane["completed"]:
                    size = game["segment"]["steps"]
                    assert 0<size<=game["age"]
                    n += size
                    direct += size
                    weight += (1-.995**size)/(1-.995)
                    starts += size==game["age"]
                    finished += 1
                    budgets += game["reason"]=="training_budget"
                assert n==512
                total += n
        print(arm,lo,total,finished,budgets,starts,direct,round(direct/total,4),round(weight/total,4))
