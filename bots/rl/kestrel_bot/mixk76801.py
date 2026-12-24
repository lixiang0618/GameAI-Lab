"""Frozen critic audit on native trajectories, one observation per player turn."""
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered
from .train import position_stats


class Values:
    def __init__(self,net):
        self.net = net
        self.frames = []

    def act(self,g):
        n = g.turn_number
        record = not self.frames or self.frames[-1]["rounds"]!=n
        if record:
            frame = position_stats(g,g.current_player)
        result = self.net.act(g)
        if record:
            self.frames.append(dict(frame,value=result[3]))
        return result


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test76801"
    root.mkdir(exist_ok=False)
    sources = [p for i in (75801,76201,76401,76701) for p in sorted((OUT/f"test{i}").glob("*.json"))]
    assert len(sources)==240

    def job(path):
        r = json.loads(path.read_text())
        a = r["base"]
        actor = Values(net)
        g = duel(actor,ref,a["seed"],a["seat"],512,r["board"])
        assert g["trace"]==a["trace"][:len(g["trace"])]
        return path.name,dict(frames=actor.frames,trace=g["trace"],result=a["result"])

    for name,g in ordered(job,[(p,) for p in sources],76801):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,len(g["frames"]))
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
