"""Exercise both seats and both production sites on every training layout."""
from .pair_openings import opening
from .train import setup
from . import encode, play


def check():
    seen = set()
    for seed in range(1000):
        name,board = opening(seed)
        if name in seen:
            continue
        seen.add(name)
        g,_ = setup(seed,1,"self",board)
        for seat in (1,2):
            assert g.current_player==seat
            _,options = encode(g)
            sites = {e.dst for e in options if e.kind=="create_unit" and e.unit=="W"}
            expected = {(x,y) for y,row in enumerate(board) for x,t in enumerate(row) if t==f"b_{seat}"}
            assert len(expected)==2 and expected<=sites
            for site in expected:
                clone = g.clone_for_search()
                play(clone,next(e for e in options if e.kind=="create_unit" and e.unit=="W" and e.dst==site))
                assert clone.get_unit_at_position(*site).player==seat
            play(g,next(e for e in options if e.kind=="end_turn"))
    assert len(seen)==10
    print("ENGINE_PASS",len(seen))


if __name__=="__main__":
    check()
