"""Audit true versus artificially split GAE on identical frozen 1024-step streams."""
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, ordered
from . import train
from .potentials import Shaper
import random


class Fixed:
    def __init__(self,ref):
        self.ref = ref

    def choose(self,rng):
        return "self",self.ref,"anchor"


def run(continuous=False):
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    ref.version = REF
    first,count = (78201,32) if continuous else (78101,64)
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed):
        random.seed(seed)
        train.np.random.seed(seed)
        torch.manual_seed(seed)
        raw = train.gae
        audit = {}

        def compare(rewards,values,ends,last,gamma,lam):
            assert gamma==1 and lam==.995 and len(rewards)==1024
            full = raw(rewards,values,ends,last,gamma,lam)
            left = raw(rewards[:512],values[:512],ends[:512],values[512],gamma,lam)
            right = raw(rewards[512:],values[512:],ends[512:],last,gamma,lam)
            assert torch.equal(right,full[512:])
            carry = float(right[0])
            expected = []
            for done in reversed(ends[:512]):
                carry = 0. if done else lam*carry
                expected.append(carry)
            assert torch.allclose(full[:512]-left,torch.tensor(expected[::-1]),atol=2e-6)
            audit.update(full=full.tolist(),split=torch.cat((left,right)).tolist(),
                         terminals=[i for i,d in enumerate(ends) if d])
            return full

        train.gae = compare
        try:
            stream,buffer = [],{}
            for j in range(8 if continuous else 1):
                age = buffer["game"][-1] if "game" in buffer else 0
                _,stats = train.collect(net,None,seed+j*1000,1024,buffer,lam=.995,long_duels=True,
                                        league=Fixed(ref),finish_reward_v1=True,shaper=Shaper("control_v1",None))
                assert len(audit["terminals"])==len(stats["completed"])
                stream.append(dict(audit,stats=stats,start_age=age))
        finally:
            train.gae = raw
        return seed,stream if continuous else stream[0]

    for seed,g in ordered(job,[(i,) for i in range(first,first+count)],first):
        with (root/f"{seed}.json").open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(seed,[r["terminals"] for r in g] if continuous else g["terminals"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    run("--continuous" in sys.argv)
