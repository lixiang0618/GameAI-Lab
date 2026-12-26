"""Replay all five versions on three archived forward openings."""
from .trace81001 import Trace, OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib
from . import KINDS, TERRAIN


class Supply(Trace):
    def __init__(self, net):
        super().__init__(net)
        self.rows = {}

    def act(self, game):
        t = game.turn_number
        gold = [game.player_gold[p] for p in (game.current_player,3-game.current_player)]
        decision = super().act(game)
        (b,_,edges),slot,_,_ = decision
        sites = edges[edges[:,0]==KINDS.index("create_unit"),3].unique().tolist()
        if t not in self.rows:
            factories = b[TERRAIN.index("b")] > 0
            owned = factories & (b[9]>0)
            self.rows[t] = dict(gold=gold,owned=int(owned.sum()),
                enemy=int((factories & (b[9]<0)).sum()),
                free=int((owned & (b[20]==0)).sum()),
                blocked=int((owned & (b[20]<0)).sum()),
                legal=sites,offered=False,bought=0,**self.forces[t])
        self.rows[t]["offered"] |= bool(sites)
        self.rows[t]["bought"] += int(KINDS[edges[slot,0]]=="create_unit")
        return decision


def main():
    torch.set_num_threads(1)
    pins = {(SOURCE/"step3323904.pt").relative_to(OUT).as_posix():PIN, **audit(OUT)}
    root = OUT/"test81801"
    root.mkdir(exist_ok=False)
    for seed,t in ((81001,13),(81002,25),(81228,14)):
        source = OUT/f"test{seed//100*100+1}"/f"{seed}-forward-1.json"
        games = json.loads(source.read_text())["games"]
        assert games.keys()==pins.keys()
        for path,pin in pins.items():
            assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
            obs = Supply(load(path)[0])
            result = match(obs,"K",seed,1,16384,"forward")
            result.update(forces=obs.forces,local=obs.snapshots,hq=obs.turns)
            for key,value in json.loads(json.dumps(result)).items():
                if key!="seconds":
                    assert games[path][key]==value,key
            with (root/f"{seed}-{path.replace('/','_')}.json").open("x") as f:
                json.dump(dict(seed=seed,path=path,t=t,result=result["result"],rows=obs.rows),f)
            print(seed,path,result["result"],flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
