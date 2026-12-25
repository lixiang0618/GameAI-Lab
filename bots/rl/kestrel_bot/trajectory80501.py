"""Frozen valley closing-time trajectory against K, paired by seed and seat."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, load, ordered
from .evaluate import match

from .threat_trial import PIN, SOURCE


PINS = {
    "cap79101/78301/step3364864.pt": "617b22e0f6300ef02647ec39806ab909ffaf6763b6b10a0df757018ffa5d1a0a",
    "cap79101/78301/step3405824.pt": "bcd72b001cf0e64a045a4ab22d32e987199a355f10c54384fae390a11f146dc1",
    "cap79101/78301/step3446784.pt": "2dcb07d19ae97f96b55d0c433c2b4c5d9bef83029615e8f4a1add22354b8a495",
    "cap79101/78301/step3487744.pt": "3dc46f1e243c5c2dd182302dec85e52e6dc41d064ac1a4b4ba574c381af836d0",
    "cap79101/78301/step3569664.pt": "2793cfa5796173b7044c7be4eba483dc2db2605bd4d9addd8cfc379705522e73",
}


def main():
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    pins = {parent: PIN, **PINS}
    models = {}
    for path, pin in pins.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path], steps = load(path)
        assert steps == int(path.split("step")[-1][:-3])
    assert len(models) == 6
    root = OUT/"test80501"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        games = {path: match(net,"K",seed,seat,16384,board) for path,net in models.items()}
        return f"{seed}-{board}-{seat}.json", dict(board=board, opponent="K", games=games)

    jobs = product(range(80501,80533), ("valley",), (1,2))
    for name, data in ordered(job,jobs,80501):
        with (root/name).open("x") as f:
            json.dump(data,f,allow_nan=False)
        print(name, *(g["result"] for g in data["games"].values()), flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
