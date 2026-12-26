from control80701_review import ROOT, json

root = ROOT/"test81801"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
files = sorted(root.glob("*.json"))
assert len(files)==15
for path in files:
    g = json.loads(path.read_text())
    rows = g["rows"]
    t = g["t"]
    r = rows.get(str(t))
    if not r:
        print(path.name,"ended")
        continue
    window = [rows[str(i)] for i in range(t,t+5) if str(i) in rows]
    print(g["seed"],g["path"][:15],g["result"],r["owned"],r["enemy"],
          r["free"],r["blocked"],len(r["legal"]),r["gold"],r["units"],r["hp"],
          len(window),sum(a["offered"] for a in window),sum(a["bought"] for a in window))
