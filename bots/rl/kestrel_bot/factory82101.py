"""Observe attacks against enemies on friendly factories in archived games."""
from .supply81901 import Supply, OUT, load, ordered, match, torch, json, hashlib, audit, SOURCE, PIN
from . import TERRAIN, KINDS


class Factory(Supply):
    def __init__(self, net):
        super().__init__(net)
        self.events = {}

    def act(self, game):
        t = game.turn_number
        decision = super().act(game)
        if t <= 17:
            (b,_,edges),slot,_,_ = decision
            sites = self.events.setdefault(t,{})
            for i in b[TERRAIN.index("b")].flatten().nonzero().flatten().tolist():
                owner = int(b[9].flatten()[i])
                occupant = int(b[20].flatten()[i])
                row = sites.setdefault(i,dict(owner=owner,occupant=occupant,offered=0,attacked=0))
                if owner==1 and occupant==-1:
                    targets = (edges[:,0]==KINDS.index("attack")) & (edges[:,3]==i)
                    row["offered"] += int(targets.any())
                    row["attacked"] += int(targets[slot])
        return decision


def main():
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    models = {}
    for path,pin in {parent:PIN,**audit(OUT)}.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path] = load(path)[0]
    jobs = []
    for first in (81901,82001):
        files = sorted((OUT/f"test{first}").glob("*.json"))
        assert len(files)==64
        for file in files:
            for path,g in json.loads(file.read_text())["games"].items():
                rows = g["supply"]
                if "18" in rows and rows["13"]["hp"][0]>rows["13"]["hp"][1] and any(
                    rows[str(t)]["blocked"] or rows[str(t)]["owned"]<2 for t in range(18)):
                    jobs.append((file,path))
    root = OUT/"test82101"
    root.mkdir(exist_ok=False)
    print("EXPECTED",len(jobs),flush=True)

    def job(file,path):
        old = json.loads(file.read_text())["games"][path]
        obs = Factory(models[path])
        new = match(obs,"K",old["seed"],old["seat"],16384,"forward")
        new["supply"] = obs.rows
        for key,value in json.loads(json.dumps(new)).items():
            if key!="seconds":
                assert old[key]==value,key
        return file.stem+"-"+path.replace("/","_")+".json",dict(
            source=file.name,path=path,result=old["result"],events=obs.events)

    for name,row in ordered(job,jobs,82101):
        with (root/name).open("x") as f:
            json.dump(row,f)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
