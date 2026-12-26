"""Compare K closing time on forward with shared parent and matched cutoffs."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, load, ordered
from .evaluate import match
from .cap79101_review import audit
from .threat_trial import PIN, SOURCE


from .supply81801 import Supply


def traced(net, seed, seat, board):
    observer = Supply(net)
    result = match(observer, "K", seed, seat, 16384, board)
    return dict(result, supply=observer.rows)


def main(first=81901):
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    pins = {parent: PIN, **audit(OUT)}
    models = {}
    for path, pin in pins.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path], steps = load(path)
        assert steps == (3323904 if path == parent else 3569664)
    assert len(models) == 5
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        games = {path: traced(net,seed,seat,board) for path,net in models.items()}
        return f"{seed}-{board}-{seat}.json", dict(board=board, opponent="K", games=games)

    jobs = product(range(first,first+32), ("forward",), (1,2))
    for name, data in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(data,f,allow_nan=False)
        print(name, *(g["result"] for g in data["games"].values()), flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    main(*map(int, sys.argv[1:]))
