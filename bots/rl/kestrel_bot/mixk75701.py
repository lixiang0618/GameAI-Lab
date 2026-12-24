"""Replay only gated games, retaining both archived controls."""
import hashlib
import json
import torch
from .mixk74701 import Ahead, REF, PATH, PIN, OUT, load, duel, ordered


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    old, _ = load(REF)
    root = OUT/"test75701"
    root.mkdir(exist_ok=False)
    files = sorted((OUT/"test74701").glob("*.json"))
    assert len(files)==48
    jobs = [(p.name,json.loads(p.read_text())) for p in files]
    assert sum(r["active"] for _,r in jobs)==17

    def replay(name,r):
        if not r["active"]:
            assert r["base"]==r["nucleus"]
            return name,dict(r,top_p=.8,reused=True)
        actor = Ahead(net)
        actor.late.threshold = .8
        seat = r["seat"]
        game = duel(actor,old,r["seed"],seat,16384,r["board"])
        assert actor.active and actor.snapshot==r["snapshot"]
        def prefix(g):
            return [p for p in g["trace"] if p["moves"][seat-1]<=2048]
        assert prefix(game)==prefix(r["base"])
        return name,dict(r,nucleus=game,top_p=.8,reused=False)

    for name,r in ordered(replay,jobs,75701):
        with (root/name).open("x") as f:
            json.dump(r,f,allow_nan=False)
        print(name,r["reused"],r["nucleus"]["result"],flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
