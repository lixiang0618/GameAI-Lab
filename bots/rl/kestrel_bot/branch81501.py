"""Isolated replay only. Compare all eight known lethal lines to original play."""
from .trace81001 import OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib
from . import encode, play, TERRAIN


class Branch:
    def __init__(self, net, turn, index):
        self.net, self.turn, self.index = net, turn, index
        self.steps = []

    def act(self, game):
        if game.turn_number != self.turn or len(self.steps) == 2:
            return self.net.act(game)
        state, edges = encode(game)
        board = state[0]
        y,x = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).nonzero().tolist()[0]
        assert game.current_player == 1 and board[20,y,x] < 0
        def targets(options):
            return [i for i,e in enumerate(options) if e.kind=="attack" and tuple(e.dst)==(x,y)]
        if not self.steps:
            options = []
            for i,e in enumerate(edges):
                if e.kind == "move":
                    clone = game.clone_for_search()
                    play(clone,e)
                    if targets(encode(clone)[1]):
                        options.append(i)
            slot = options[self.index]
        else:
            slot, = targets(edges)
        with torch.no_grad():
            dist,value = self.net([state])
            dist.sample()  # Consume the same policy draw as an unforced decision.
        play(game,edges[slot])
        self.steps.append(state[2][slot].tolist())
        if len(self.steps)==2:
            assert not any((u.x,u.y)==(x,y) for u in game.units)
        return state,slot,float(dist.logits[0,slot]),value.item()


def main():
    torch.set_num_threads(1)
    pins = {(SOURCE/"step3323904.pt").relative_to(OUT).as_posix():PIN, **audit(OUT)}
    root = OUT/"test81501"
    root.mkdir(exist_ok=False)
    count = 0
    for file in sorted((OUT/"test81401").glob("*.json")):
        row = json.loads(file.read_text())
        if row["reason"]!="hq_capture" or not any(h==0 for _,h in row["hits"]):
            continue
        assert all(h==0 for _,h in row["hits"])
        path = row["path"]
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pins[path]
        net,_ = load(path)
        seed = int(row["source"][:5])
        old = json.loads((OUT/f"test{seed//100*100+1}"/row["source"]).read_text())["games"][path]
        assert old["seat"]==1
        runs = []
        for idx in range(-1,len(row["hits"])):
            policy = net if idx<0 else Branch(net,row["turn"],idx)
            result = match(policy,"K",seed,1,16384,"forward")
            if idx<0:
                for k,v in json.loads(json.dumps(result)).items():
                    if k!="seconds":
                        assert old[k]==v,k
            else:
                assert len(policy.steps)==2
                result["forced"] = policy.steps
                count += 1
            runs.append(result)
            print(seed,idx,result["result"],result["reason"],result["round"],flush=True)
        with (root/file.name).open("x") as f:
            json.dump(runs,f,allow_nan=False)
    assert count==8
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
