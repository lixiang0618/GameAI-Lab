"""Compare both actors conditional on the same Warrior attacking now."""
from .exchange105301 import job as replay, s, torch, json, ordered, KINDS


def probe(state,a):
    edges = state[2]
    mask = (edges[:,0]==KINDS.index("attack")) & (edges[:,2]==edges[a,2])
    hp = (state[0][21].flatten()[edges[mask,3]]*20).round()
    assert hp.min()>0
    metrics = []
    for net in (s.policy,s.lane.enemy):
        dist,_ = net([state])
        p = dist.logits[0,mask].softmax(0)
        metrics.append([float(p@hp),float(p[hp==hp.min()].sum())])
    return [len(hp),int(hp.min()),int(hp.max()),metrics]


def job(seed,seat):
    name,rows = replay(seed,seat,probe)
    saved = json.loads((s.train.OUT/"test105301"/name).read_text())
    assert [r and r[:6] for r in rows]==saved
    return name,[r and r[6] for r in rows]


if __name__=="__main__":
    root = s.train.OUT/"test105401"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(104701,104765) for seat in (1,2)]
    for name,rows in ordered(job,jobs,105401):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
