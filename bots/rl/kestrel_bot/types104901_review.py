from control80701_review import ROOT,json
from statistics import mean


def review():
    root = ROOT/"test104901"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    costs = {}
    games = []
    for seed in range(104701,104765):
        for seat in (1,2):
            name = f"{seed}-{seat}.json"
            rows = json.loads((root/name).read_text())
            saved = json.loads((ROOT/"test104801"/name).read_text())["marks"]
            for n,pair in rows.items():
                assert len(pair)==2
                for i,r in enumerate(pair):
                    assert sum(r["dead"].values())==saved[int(n)-1]["losses"][i]
                    for t,b in r["buy"].items():
                        c = costs.setdefault(t,r["spent"][t]//b)
                        assert c*b==r["spent"][t] and r["dead"].get(t,0)<=b
            games.append(rows)
    print(costs)
    for n in ("10","20","40","60","80"):
        for seat,sub in enumerate((games,games[::2],games[1::2])):
            def delta(k,t):
                return mean(g[n][0][k].get(t,0)-g[n][1][k].get(t,0) for g in sub)
            spent,dead = [sum(delta(k,t)*c for t,c in costs.items()) for k in ("buy","dead")]
            print(n,seat,round(spent,1),round(dead,1),round(spent-dead,1))
            if n=="80":
                print({t:(round(delta("buy",t),2),round(delta("dead",t)*c,1)) for t,c in costs.items()})


if __name__=="__main__":
    review()
