import unittest
from bots.search.atlas_bot.tree import start, choices
from bots.search.atlas_bot.example import recorded_path


class AtlasTests(unittest.TestCase):
    def test_opening_counts(self):
        root = start()
        self.assertIsNone(root.max_turns)
        self.assertEqual(root.grid.width, 15)
        self.assertEqual(root.grid.height, 15)
        levels = [root]
        for size in (7, 23, 211):
            levels = [e.apply(s) for s in levels for e in choices(s)]
            self.assertEqual(len(levels),size)
        self.assertEqual(root.units, [])
        self.assertEqual(root.player_gold, {1:250,2:250})

    def test_chance(self):
        for x,y,p in [(3,0,0.30),(2,0,0.15)]:
            g = start()
            rogue = g.place_unit("R",x,y,1)
            g.place_unit("W",x+1,y,2)
            hits = [e for e in choices(g) if e.kind=="attack"]
            self.assertEqual([e.probability for e in hits],[p,1-p])
            dodge, hit = [e.apply(g) for e in hits]
            self.assertEqual(dodge.units[0].health,rogue.health)
            self.assertLess(hit.units[0].health,rogue.health)
            self.assertEqual(dodge.rng.getstate(),hit.rng.getstate())
            self.assertNotEqual(g.rng.getstate(),hit.rng.getstate())

    def test_real_branch(self):
        path = recorded_path()
        self.assertEqual(len(path),286)
        g = start()
        for edge in path[:-1]:
            g = edge.apply(g)
        edges = choices(g)
        self.assertEqual(len(edges),100)
        self.assertEqual(path[-1].apply(g).winner,1)
        self.assertFalse(next(e for e in edges if e.kind=="end_turn").apply(g).game_over)
        self.assertEqual(choices(path[-1].apply(g)),[])
