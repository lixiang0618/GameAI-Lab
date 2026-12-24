"""Training-only factory pairs. Keep evaluation layouts out of the sampler."""
from random import Random
from decision_space.valley import VALLEY


def opening(seed):
    rng = Random(seed+7750100)
    board = [row[:] for row in VALLEY]
    if rng.randrange(2)==0:
        return "valley",board
    # Both factories move, without using either forward test location.
    a = rng.choice(((3,2),(4,1),(4,3)))
    b = rng.choice(((2,3),(1,4),(3,3)))
    for (x,y),(u,v) in zip(((2,1),(1,2)),(a,b)):
        for owner in (1,2):
            assert board[y][x]==f"b_{owner}" and board[v][u] in ("p","r","f")
            board[y][x],board[v][u] = board[v][u],board[y][x]
            x,y,u,v = 14-x,14-y,14-u,14-v
    return f"pair_{a[0]}{a[1]}_{b[0]}{b[1]}",board
