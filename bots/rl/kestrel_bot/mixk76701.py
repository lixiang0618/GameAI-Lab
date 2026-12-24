"""Prospective matched replication. Non-triggered pairs reuse the identical native trajectory."""
from itertools import product
from .mixk76601 import Delay, torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered, KINDS


class Track:
    def __init__(self,net,attacks):
        self.net,self.attacks = net,attacks

    def act(self,g):
        turn,side = g.turn_number,g.current_player
        result = self.net.act(g)
        if KINDS[result[0][2][result[1],0].item()]=="attack":
            self.attacks.append([side,turn])
        return result


class Probe(Delay):
    def __init__(self,net,attacks):
        super().__init__(net)
        self.tracker = Track(net,attacks)

    def act(self,g):
        if self.change is not None:
            return self.tracker.act(g)
        assert not self.tracker.attacks
        return super().act(g)


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test76701"
    root.mkdir(exist_ok=False)

    def job(seed,board,seat):
        attacks = []
        base = duel(Track(net,attacks),Track(ref,attacks),seed,seat,16384,board)
        first = attacks[0] if attacks else None
        trial = change = after = None
        if first and first[0]==seat:
            replay = []
            actor = Probe(net,replay)
            trial = duel(actor,Track(ref,replay),seed,seat,16384,board)
            change = actor.change
            assert change["turn"]==first[1]
            after = replay[0] if replay else None
        return f"{seed}-{board}-{seat}.json",dict(base=base,trial=trial,first=first,
            after=after,change=change,board=board,path=PATH,reference=REF)

    jobs = list(product(range(76701,76717),("valley","forward","open"),(1,2)))
    for name,g in ordered(job,jobs,76701):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["base"]["result"],(g["trial"] or {}).get("result"),g["first"],g["after"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
