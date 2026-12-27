"""D370 frozen projection ablation, identical archived weights and evaluation seeds."""
from itertools import product
from .seat106501 import s, torch, json, play, script, sha256, ordered

PIN = "8dba6a19138cab8452d16d7497ff994db918e853faed60c9190a45e2395e691d"

if __name__ == "__main__":
    torch.set_num_threads(1)
    path = "hq107701/span512/step3569664.pt"
    assert sha256((s.train.OUT/path).read_bytes()).hexdigest() == PIN
    net,step = s.load(path)
    assert step==3569664 and net.hq.weight.norm()>0
    with torch.no_grad():
        net.hq.weight.zero_()
    old,step = s.load(s.ROOT+"step3241984.pt")
    assert step==3241984
    root = s.train.OUT/"test108001"
    root.mkdir(exist_ok=False)

    def job(name, seed, seat):
        game = play(net,old,seed,seat) if name=="old" else script(net,name,seed,seat)
        return f"{seed}-{name}-{seat}.json",dict(game=game,opponent=name,pin=PIN,projection="zero")

    seeds = [base+i for i in range(32) for base in (106501,106801)]
    for name,row in ordered(job, product(("B","old"),seeds,(1,2)),108001):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,row["game"]["result"],flush=True)
    print("TEST_COMPLETE")
