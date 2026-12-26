"""Compare consecutive frozen PPO batches with and without post-hoc diagnostics."""
from hashlib import sha256
from .coverage82901 import s, rng, measure, pickle, json
from .eval_pool import ordered


def replay(index, offset, mode, observe):
    s.init()
    s.lane.activate(index)
    weights = pickle.dumps(s.policy.state_dict())
    rows = []
    for block in (80,81):
        raw = s.sample(index,block,weights,horizon=1024,seed_offset=offset,
                       vary=mode,late_k=True,gae_span=512)
        arrays,stats = pickle.loads(raw)
        digest = sha256()
        for a in arrays:
            digest.update(a.tobytes())
        before = rng()
        groups = measure(raw) if observe else None
        assert before==rng()
        rows.append(dict(batch=digest.hexdigest(),rng=sha256(before).hexdigest(),
                         actions=sha256(arrays[4].tobytes()).hexdigest(),
                         continued=stats["continued"],groups=groups))
    return rows


def job(index,offset,mode):
    plain = replay(index,offset,mode,False)
    traced = replay(index,offset,mode,True)
    for a,b in zip(plain,traced):
        assert a==dict(b,groups=None)
    return f"{index}-{offset}-{mode}.json",traced


def main():
    s.torch.set_num_threads(1)
    root = s.train.OUT/"test83001"
    root.mkdir(exist_ok=False)
    jobs = [(i,83001+100*j,mode) for j in range(4) for i in range(4) for mode in (False,"pair")]
    for name,rows in ordered(job,jobs,83001):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,rows[1]["continued"],flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
