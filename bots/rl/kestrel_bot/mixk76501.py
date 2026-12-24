"""Replay native openings, sampling at equal completed turns on both sides."""
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered
from .train import position_stats
from . import KINDS, TYPES


class Recorder:
    def __init__(self,net,seat,events):
        self.net,self.seat,self.events = net,seat,events

    def act(self,g):
        side = g.current_player
        result = self.net.act(g)
        kind,unit,_,_ = result[0][2][result[1]].tolist()
        action = KINDS[kind]
        if action in ("end_turn","create_unit","attack","seize"):
            self.events.append(dict(side=side,action=action,recruit=TYPES[unit] if unit<8 else None,
                                    gold=g.player_gold[side],**position_stats(g,self.seat)))
        return result


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    sources = [p for i in (75801,76201,76401) for p in sorted((OUT/f"test{i}").glob("*.json"))]
    assert len(sources)==144
    root = OUT/"test76501"
    root.mkdir(exist_ok=False)

    def job(path):
        r = json.loads(path.read_text())
        base = r["base"]
        seat = base["seat"]
        events = []
        game = duel(Recorder(net,seat,events),Recorder(ref,seat,events),base["seed"],seat,512,r["board"])
        assert game["trace"]==base["trace"][:len(game["trace"])]
        return path.name,dict(events=events,trace=game["trace"],result=base["result"],seat=seat)

    for name,g in ordered(job,[(p,) for p in sources],76501):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,len(g["events"]))
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
