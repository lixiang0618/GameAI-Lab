"""Compare two training seeds on identical development games. Resample whole openings."""
from seat106501_review import ROOT, SCORE, json, np, Counter, sha256
from hq108001_review import scores

folder = ROOT/"test108301"
assert len(list(folder.glob("*.json")))==256
assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text().splitlines()
pins = {k:sha256((ROOT/k/"span512/step3569664.pt").read_bytes()).hexdigest()
        for k in ("credit78301","hq108101")}
draws = np.random.default_rng(373).multinomial(64,[1/64]*64,10000)
for name in ("B","old"):
    initial = scores(name,(107801,107901))-scores(name,(106501,106801))
    games = {k:[] for k in pins}
    for start in (106501,106801):
        for seed in range(start,start+32):
            for seat in (1,2):
                row=json.loads((folder/f"{seed}-{name}-{seat}.json").read_text())
                assert row["pins"]==pins and row["opponent"]==name
                for k in pins:
                    g=row["games"][k]
                    assert (g["seed"],g["seat"])==(seed,seat)
                    games[k].append(g)
    values=[]
    for k,rows in games.items():
        print(name,k,Counter((g["result"],g["reason"]) for g in rows))
        print("open at 4096, 200 rounds",*[sum(mark in g["marks"] for g in rows) for mark in ("4096","round200")])
        values.append(np.array([SCORE[g["result"]] for g in rows]).reshape(64,2))
    replication=values[1]-values[0]
    for label,diff in (("original",initial),("replication",replication),("difference",replication-initial)):
        print(label,diff.sum(0),diff.sum(),np.quantile(draws@diff.sum(1),[.025,.975]))
