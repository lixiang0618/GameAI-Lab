"""Replay archived HQ entries, probing cloned states without intervening."""
from .trace81001 import Trace, OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib
from . import encode, play, KINDS


def attacks(edges, h):
    return bool(((edges[:,0] == KINDS.index("attack")) & (edges[:,3] == h)).any())


class Probe(Trace):
    report = None

    def act(self, game):
        if self.report is None and self.hq is not None and game.turn_number not in self.forces:
            state, options = encode(game)
            h = self.hq
            if state[0][20].flatten()[h] < 0:
                moves = possible = 0
                for edge in options:
                    if edge.kind != "move":
                        continue
                    clone = game.clone_for_search()
                    play(clone, edge)
                    moves += 1
                    assert clone.current_player == game.current_player
                    possible += int(attacks(encode(clone)[0][2], h))
                assert all(torch.equal(a,b) for a,b in zip(state, encode(game)[0]))
                self.report = dict(turn=game.turn_number, direct=attacks(state[2],h),
                                   moves=moves, possible=possible)
        return super().act(game)


def main():
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    models = {}
    for path,pin in {parent: PIN, **audit(OUT)}.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path] = load(path)[0]
    root = OUT/"test81301"
    root.mkdir(exist_ok=False)
    for first in (81001,81101,81201):
        files = sorted((OUT/f"test{first}").glob("*.json"))
        assert len(files)==64
        for file in files:
            for path,old in json.loads(file.read_text())["games"].items():
                if not old["hq"]:
                    continue
                obs = Probe(models[path])
                new = match(obs,"K",old["seed"],old["seat"],16384,"forward")
                new.update(forces=obs.forces,local=obs.snapshots,hq=obs.turns)
                new = json.loads(json.dumps(new))
                assert obs.report["turn"] == min(map(int,old["hq"]))
                for key in new:
                    if key != "seconds":
                        assert new[key] == old[key], (file,path,key)
                data = dict(path=path,source=file.name,result=new["result"],
                            reason=new["reason"],**obs.report)
                name = file.stem+"-"+path.replace("/","_")+".json"
                with (root/name).open("x") as f:
                    json.dump(data,f)
                print(name,obs.report,flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    main()
