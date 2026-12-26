"""Frozen K-only comparison of valley and training-only factory layouts."""
from unittest.mock import patch
from .coverage82901 import s, rng, measure, pickle, json
from .pair_openings import opening
from .eval_pool import ordered


def job(index,offset,metric=None):
    results = {}
    original = s.train.setup
    for mode in ("valley","pair"):
        s.init()
        s.lane.pool = [None]
        s.lane.cursor = 0
        starts = []
        candidate = offset+index
        layout_name,variant = opening(candidate)
        while layout_name=="valley":
            candidate += 4
            layout_name,variant = opening(candidate)

        def setup(seed,seat,name,board):
            assert name=="K"
            layout = "valley"
            if mode=="pair":
                layout,board = layout_name,[row[:] for row in variant]
            starts.append((seed,seat,layout))
            return original(seed,seat,name,board)

        with patch.object(s.train,"setup",setup):
            raw = s.sample(index,80,pickle.dumps(s.policy.state_dict()),
                           fixed_seat=1+index%2,horizon=1024,seed_offset=offset,gae_span=512)
        if metric is not None:
            results[mode] = dict(starts=starts,**metric(raw))
            continue
        before = rng()
        groups = measure(raw)
        assert before==rng() and list(groups)==["valley|K"]
        results[mode] = dict(starts=starts,counts=groups["valley|K"])
    assert results["pair"]["starts"][0][:2]==results["valley"]["starts"][0][:2]
    return f"{offset}-{index}.json",results


def main():
    s.torch.set_num_threads(1)
    root = s.train.OUT/"test86601"
    root.mkdir(exist_ok=False)
    jobs = [(i,86601+100*j) for j in range(16) for i in range(4)]
    for name,row in ordered(job,jobs,86601):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
