"""Follow the exact 94601 prefix to terminal or 8192 own decisions."""
from .exposure94601 import trace, s, torch, json, ordered


@torch.no_grad()
def job(index, offset, fresh=False):
    name = f"{offset}-{index}.json"
    source = [None,None] if fresh else json.loads((s.train.OUT/"test94601"/name).read_text())
    rows = []
    for reverse, saved in zip((True,False), source):
        row = trace(index,offset,reverse)
        if not fresh:
            assert json.loads(json.dumps(row))==saved
        if row["end"]:
            end = row["end"]
            rows.append(dict(age=row["n"],result=end["result"],reason=end["reason"],
                             position=end["position"],marks={}))
            if fresh:
                rows[-1]["prefix"] = row
            continue
        g,seat,opponent,enemy,snapshot,age = s.carry["game"]
        assert age==1024 and opponent=="K" and seat==1+index%2
        marks = {}
        while not g.game_over and age<8192:
            if age in (1024,4096) or (g.turn_number>=200 and "round200" not in marks):
                point = dict(age=age,**s.train.position_stats(g,seat))
                if age in (1024,4096):
                    marks[str(age)] = point
                if g.turn_number>=200:
                    marks.setdefault("round200",point)
            s.policy.act(g)
            s.train.respond(g,seat,enemy,snapshot)
            age += 1
        rows.append(dict(age=age,result=s.train.outcome(g,seat),marks=marks,
                         position=s.train.position_stats(g,seat),
                         reason=g.end_reason if g.game_over else "open"))
        if fresh:
            rows[-1]["prefix"] = row
    return name,rows


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh",action="store_true")
    fresh = parser.parse_args().fresh
    first = 101001 if fresh else 97801
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(i,(first if fresh else 94601)+100*j,fresh) for j in range(32) for i in range(4)]
    for name,rows in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
