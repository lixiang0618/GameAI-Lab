"""Validate paired cells and report wins/losses/open and HQ losses."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

first = int(sys.argv[1]) if len(sys.argv)>1 else 72901
trial = {72901: 72801, 73001: 72801, 73201: 73101}[first]
root = Path(f"outputs/kestrel/ccnu/test{first}")
models = ("ordinary", "warning", "mixk")
boards = ("valley", "open", "forward")
assert len(list(root.glob("*.json"))) == 288
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
games = {}
for key in product(range(first,first+8), boards, (1,2), ("K","B"), models):
    seed, board, seat, opp, model = key
    g = json.loads((root/("-".join(map(str,key))+".json")).read_text())
    assert tuple(g[k] for k in ("seed","board","seat","opponent","model")) == key
    assert g["path"] == ("mixk70001/batch2048/step3569664.pt" if model=="mixk"
                          else f"warn{trial}_{model}/step3610624.pt")
    assert 0 <= g["decisions"] <= 8192 and g["result"] in ("win","loss","open")
    assert g["result"]!="open" or g["decisions"]==8192
    games[key] = g
for limit in (4096,8192):
    def outcome(g):
        return g["result"] if g["decisions"]<=limit else "open"
    for m in models:
        rows = [g for g in games.values() if g["model"]==m]
        def summary(group):
            c = Counter(outcome(g) for g in group)
            return (c["win"],c["loss"],c["open"],sum(outcome(g)=="loss" and
                    g["reason"]=="hq_capture" for g in group))
        print(limit,m,summary(rows),*[summary([g for g in rows if tag in
              (g["board"],g["opponent"])]) for tag in ("K","B",*boards)])
    print(Counter((outcome(g),outcome(games[key[:-1]+("warning",)]))
                  for key,g in games.items() if key[-1]=="ordinary"))
