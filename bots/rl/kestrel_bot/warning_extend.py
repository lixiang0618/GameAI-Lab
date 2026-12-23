"""Replay only the two censored games. Never overwrite the original scores."""
import json
import torch
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .independent_trial import Independent
from .train import OUT


def run():
    torch.set_num_threads(1)
    root = OUT/"test73302"
    root.mkdir(exist_ok=False)

    def play(first, seed, board):
        source = OUT/f"test{first}"/f"{seed}-{board}-1-K-warning.json"
        old = json.loads(source.read_text())
        assert old["result"] == "open" and old["decisions"] == 8192
        actor = Independent(load(old["path"])[0], True, seed*100+1)
        game = match(actor, "K", seed, 1, 16384, board)
        assert game["checkpoints"][:16] == old["checkpoints"]
        samples = game["potential_samples"]
        assert json.loads(json.dumps(samples[:64])) == old["potential_samples"]
        assert all(samples[64][k] == v for k,v in old["position"].items())
        return dict(game, source=str(source), board=board, path=old["path"])

    for g in ordered(play, [(72901,72906,"valley"), (73201,73204,"open")], 73302):
        with (root/f"{g['seed']}.json").open("x") as f:
            json.dump(g, f, allow_nan=False)
        print(g["seed"], g["result"], g["decisions"], g["position"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
