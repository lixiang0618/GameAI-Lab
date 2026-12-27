"""Verify paired seed-zero outcomes against local checkpoint hashes."""
from seat106501_review import ROOT, SCORE, json, np, Counter, compare, sha256

folder = ROOT/"test108201"
assert len(list(folder.glob("*.json"))) == 192
assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text().splitlines()
pins = {k:sha256((ROOT/k/"span512/step3569664.pt").read_bytes()).hexdigest()
        for k in ("credit78301","hq108101")}
scores = {k:{} for k in pins}
for name in ("B","K","old"):
    games = {k:[] for k in pins}
    for seed in range(108201,108233):
        for seat in (1,2):
            row = json.loads((folder/f"{seed}-{name}-{seat}.json").read_text())
            assert row["pins"]==pins and row["opponent"]==name
            for k in pins:
                g = row["games"][k]
                assert (g["seed"],g["seat"])==(seed,seat)
                n = max(g["moves"]) if name=="old" else g["steps"]
                assert n<=8192 and (g["result"]!="open" or n==8192)
                games[k].append(g)
    for k,rows in games.items():
        scores[k][name] = np.array([SCORE[g["result"]] for g in rows]).reshape(32,2)
        print(name,k,Counter((g["result"],g["reason"]) for g in rows))
        for mark in ("4096","round200"):
            print(mark,Counter((g["result"],m["hp"][0]>m["hp"][1]) for g in rows
                               if (m:=g["marks"].get(mark))))
compare(scores["credit78301"],scores["hq108101"])
