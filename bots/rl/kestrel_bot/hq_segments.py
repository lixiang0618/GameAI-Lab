"""Attribute pre-action HQ occupation to episodes in worker-major order."""


def annotate(lanes, flags, horizon):
    if len(flags) != len(lanes) * horizon:
        raise ValueError("bad rollout length")
    for i, lane in enumerate(lanes):
        offset = i * horizon
        parts = list(lane["completed"])
        if lane["segment"] is not None:
            parts.append(lane)
        for part in parts:
            n = part["segment"]["steps"]
            start = part["age"] - n
            if n <= 0 or start < 0 or offset + n > (i + 1) * horizon:
                raise ValueError("invalid episode split")
            hits = flags[offset:offset+n]
            part["hq_frames"] = sum(hits)
            # One-based decision index in this game, first hit in this fragment.
            part["hq_first_in_segment"] = start + hits.index(True) + 1 if any(hits) else None
            offset += n
        if offset != (i + 1) * horizon:
            raise ValueError("missing episode frames")
