from control80701_review import ROOT,json
from collections import Counter
from statistics import median


def review(first=97801):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    games = []
    for j in range(32):
        for i in range(4):
            name = f"{(94601 if first==97801 else first)+100*j}-{i}.json"

            pair = json.loads((root/name).read_text())
            pre = (json.loads((ROOT/"test94601"/name).read_text()) if first==97801
                   else [r["prefix"] for r in pair])
            assert len(pair)==len(pre)==2
            for r,b in zip(pair,pre):
                assert b["n"]<=r["age"]<=8192
                assert r["result"]!="open" or r["age"]==8192
                if b["end"]:
                    assert r["result"]==b["end"]["result"] and r["age"]==b["n"]
                r["hit"] = any(t<min(x["n"] for x in pre) for t in b["occupied"])
            games.append(pair)
    print(Counter(tuple(r["result"] for r in p) for p in games))
    for rows in zip(*games):
        for sub in (rows, rows[::2],rows[1::2]):
            print(Counter(r["result"] for r in sub),Counter(r["result"] if r["age"]<=4096 else "open" for r in sub))
        print(Counter((r["hit"],r["result"]) for r in rows))
        print(Counter((r["reason"],r["result"]) for r in rows))
        for k in ("1024","4096","round200"):
            subset = [(r["marks"][k],r["result"]) for r in rows if k in r["marks"]]
            print(k,len(subset), Counter(result for m,result in subset if all(m[t][0]>m[t][1] for t in ("units","hp"))))
        print("median rounds",median(r["position"]["rounds"] for r in rows))


if __name__=="__main__":
    import sys
    review(int(sys.argv[1]) if len(sys.argv)>1 else 97801)
