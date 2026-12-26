from control80701_review import ROOT, json

root = ROOT/"test81401"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
expected = {p.name for p in (ROOT/"test81301").glob("*.json")
            if json.loads(p.read_text())["possible"]}
for path in sorted(root.glob("*.json")):
    expected.remove(path.name)
    data = json.loads(path.read_text())
    hits = data.pop("hits")
    assert data == json.loads((ROOT/"test81301"/path.name).read_text())
    assert len(hits) == data["possible"]
    print(data["result"],data["reason"],len(hits),min(hp for _,hp in hits))
assert not expected
