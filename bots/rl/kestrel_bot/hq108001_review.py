"""Paired net-score differences for fixed weights and training drift."""
from seat106501_review import ROOT, SCORE, json, np, Counter

def scores(name, folders):
    data=[]
    for start,folder in zip((106501,106801),folders):
        for seed in range(start,start+32):
            for seat in (1,2):
                r=json.loads((ROOT/f"test{folder}"/f"{seed}-{name}-{seat}.json").read_text())
                g=r["game"]
                assert (g["seed"],g["seat"],r["opponent"])==(seed,seat,name)
                if folder==108001:
                    assert r["projection"]=="zero"
                    ref=107801 if start==106501 else 107901
                    assert r["pin"]==json.loads((ROOT/f"test{ref}"/f"{seed}-{name}-{seat}.json").read_text())["pin"]
                data.append(SCORE[g["result"]])
    print(name,folders,Counter(data))
    return np.array(data).reshape(64,2)

if __name__=="__main__":
    draws=np.random.default_rng(370).multinomial(64,[1/64]*64,10000)
    for name in ("B","old"):
        control=scores(name,(106501,106801))
        full=scores(name,(107801,107901))
        zero=scores(name,(108001,108001))
        for label,diff in (("full-zero",full-zero),("zero-control",zero-control)):
            print(label,diff.reshape(2,-1).sum(1),diff.sum(),np.quantile(draws@diff.sum(1),[.025,.975]))
