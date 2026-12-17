# Rotate the north half to give both seats equal access to roads and crossings.
NORTH = [row.split() for row in (
    "p p p f f p m p p p f f p o o",
    "p h_1 b_1 r r r r r r p f p p p o",
    "p b_1 p p f p m w r p m m p p p",
    "f r p f p p p w r r r r t p f",
    "f r p m m p f w w p f p r p f",
    "p r r r r r p p w p p p r m p",
    "m p f w w r p f p p m p r p p",
)]
VALLEY = NORTH + ["p p p w p r r t r r p w p p p".split()] + [row[::-1] for row in NORTH[::-1]]
for row in VALLEY[8:]:
    row[:] = [tile.replace("_1", "_2") for tile in row]
