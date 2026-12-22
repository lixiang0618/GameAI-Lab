"""Temper seat imbalance without changing rollout order or discarding long games."""


def actor_weights(lanes, horizon):
    seats = []
    for lane in lanes:
        games = lane["completed"] + ([lane] if lane["cut"] else [])
        lengths = [g["age"] for g in games]
        carried = sum(lengths) - horizon
        assert carried >= 0 and bool(carried) == lane["continued"]
        lengths[0] -= carried
        for g, n in zip(games, lengths):
            assert n > 0 and g["seat"] in (1, 2)
            seats.extend([g["seat"]] * n)
    total = len(seats)
    first = seats.count(1)
    # Virtual batch per seat keeps the largest weight below twice the mean.
    raw = [1 / (n + total) for n in (first, total - first)]
    scale = total / (first * raw[0] + (total - first) * raw[1])
    weights = [raw[s - 1] * scale for s in seats]
    assert abs(sum(weights) - total) < 1e-7 and max(weights) <= 2
    return weights, dict(first=first, weighted_first=first * raw[0] * scale)
