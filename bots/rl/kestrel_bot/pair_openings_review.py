from collections import Counter
from pathlib import Path
from random import getstate
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from decision_space.valley import VALLEY as original
from bots.rl.kestrel_bot.pair_openings import opening

root = Path("outputs/kestrel/ccnu")
metrics = root/"mixk70001/batch2048/metrics.jsonl"
counts = Counter()
for line in metrics.read_text().splitlines():
    for lane in json.loads(line)["lanes"]:
        counts.update(lane["board_steps"])
print(counts)
assert counts=={"valley":245760}

snapshot = repr(original)
state = getstate()
layouts = {}
for i in range(1000):
    name,board = opening(i)
    assert (name,board)==opening(i)
    assert Counter(sum(board,[]))==Counter(sum(original,[]))
    assert layouts.setdefault(name,board)==board
    for y,row in enumerate(board):
        for x,t in enumerate(row):
            if t=="b_1":
                assert board[14-y][14-x]=="b_2"
                assert (x,y) not in ((5,2),(3,5))
assert state==getstate() and repr(original)==snapshot
assert len(set(map(str,layouts.values())))==10
print("PASS",len(layouts))
