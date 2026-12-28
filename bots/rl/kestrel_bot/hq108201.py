"""Frozen seed-zero training replication, two policies per paired opening."""
from .seat106501 import s, torch, json, play, script, sha256, ordered, product

PINS = {"credit78301":"f48761d5878e89bdf54123d169306441a08ae3206ffc88e810f2fdcd23c28e9b",
        "hq108101":"2b2869b84549991b49c717c225afb42ddcf81f11bcdeddc3a68672fcfe158afe"}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--matched',action='store_true')
    matched = parser.parse_args().matched
    first = 108301 if matched else 108201
    torch.set_num_threads(1)
    models = {}
    for tag,pin in PINS.items():
        path = tag+"/span512/step3569664.pt"
        assert sha256((s.train.OUT/path).read_bytes()).hexdigest()==pin
        models[tag],step = s.load(path)
        assert step==3569664 and hasattr(models[tag],"hq")==tag.startswith("hq")
    old,step = s.load(s.ROOT+"step3241984.pt")
    assert step==3241984
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed,name,seat):
        games = {tag:play(net,old,seed,seat) if name=="old" else script(net,name,seed,seat)
                 for tag,net in models.items()}
        return f"{seed}-{name}-{seat}.json",dict(games=games,opponent=name,pins=PINS)

    jobs = product(range(108201,108233),("B","K","old"),(1,2))
    if matched:
        seeds = [base+i for i in range(32) for base in (106501,106801)]
        jobs = product(seeds,('B','old'),(1,2))
    for name,row in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
