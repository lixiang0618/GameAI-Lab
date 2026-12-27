from control80701_review import ROOT,json
from statistics import mean


def review():
    root = ROOT/"test104801"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    rows = []
    for seed in range(104701,104765):
        for seat in (1,2):
            r = json.loads((root/f"{seed}-{seat}.json").read_text())
            assert (r["seed"],r["seat"])==(seed,seat)
            assert set(r["checked"])=={"256","512","1024","2048"}
            for n,m in enumerate(r["marks"],1):
                assert m["rounds"]==n
                for i,c in enumerate(m["counts"]):
                    assert c["end_turn"]==n
                    assert c.get("create_unit",0)-m["losses"][i]==m["units"][i]
            rows.append(r)
    keys = ("create_unit","losses","units","hp","attack","gold")
    print(keys)
    for n in (10,20,40,60,80):
        for seat in (0,1,2):
            marks = [r["marks"][n-1] for r in rows if len(r["marks"])>=n and seat in (0,r["seat"])]
            def diff(m,k):
                a,b = m[k] if k in m else [c.get(k,0) for c in m["counts"]]
                return a-b
            print(n,seat,len(marks),[round(mean(diff(m,k) for m in marks),2) for k in keys])


if __name__=="__main__":
    review()
