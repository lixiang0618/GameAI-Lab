from control80701_review import ROOT, json, product

root = ROOT/"test80801"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json"))) == 96
for board in ("valley", "forward", "open"):
    rows = []
    for seed, seat in product(range(80801,80817), (1,2)):
        data = json.loads((root/f"{seed}-{board}-{seat}.json").read_text())
        row = data["games"]
        assert data["board"] == board and len(row) == 5
        assert all((g["seed"],g["seat"],g["opponent"]) == (seed,seat,"K") for g in row.values())
        rows.append(row)
    for key in rows[0]:
        games = [r[key] for r in rows]
        wins = [g for g in games if g["result"] == "win"]
        print(board,key.split("/step")[0],sum(g["decisions"]<=4096 for g in wins),
              len(wins),sum(g["decisions"]>4096 for g in games))
    for trial in (78301, 78601):
        short = f"credit{trial}/span512/step3569664.pt"
        long = f"cap79101/{trial}/step3569664.pt"
        duration = density = total = count = 0
        for row in rows:
            a,b = row[short],row[long]
            if a["result"] == b["result"] == "win":
                count += 1
                x,y = a["round"],b["round"]
                u,v = a["decisions"]/x,b["decisions"]/y
                duration += (y-x)*(u+v)/2
                density += (v-u)*(x+y)/2
                total += b["decisions"]-a["decisions"]
        assert abs(duration+density-total) < 1e-6
        print(board,trial,count,*(round(n/count,1) for n in (total,duration,density)))
        if board == "forward":
            for path in (short,long):
                print(path,[(g["seat"],g["round"],g["reason"]) for g in
                            (r[path] for r in rows) if g["result"] == "loss"])
