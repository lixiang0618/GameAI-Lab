"""Count paired transitions without treating shared controls as independent."""
from collections import Counter
from control80701_review import ROOT, json

root = ROOT/"test81601"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json"))) == 96
for seed,n in ((81001,5),(81002,3),(81228,3)):
    rows = [json.loads((root/f"{seed}-{draw}.json").read_text()) for draw in range(81601,81633)]
    assert all(len(row)==n for row in rows)
    assert len({r["signature"] for row in rows for r in row})==1
    assert all([r["steps"] for r in row]==[r["steps"] for r in rows[0]] for row in rows)
    print(seed,Counter(row[0]["result"] for row in rows))
    for i in range(1,n):
        print(i,Counter((row[0]["result"],row[i]["result"]) for row in rows))
