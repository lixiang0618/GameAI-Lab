import csv
from pathlib import Path
from statistics import mean, median
import unittest


class PublishedResults(unittest.TestCase):
    def test_matrix_matches_manifest(self):
        root = Path(__file__).resolve().parents[1] / "docs" / "crossplay"
        def rows(name):
            with (root / name).open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        games = rows("games.csv")
        pairs = rows("pairs.csv")
        names = {"Random", "Beginner", "Medium", "Advanced", "Master"}
        self.assertEqual(len(games), 60)
        self.assertEqual(len(pairs), 20)
        self.assertEqual({(r["agent"],r["opponent"]) for r in pairs},
                         {(a,b) for a in names for b in names if a != b})
        for row in pairs:
            a,b = row["agent"],row["opponent"]
            group = [r for r in games if {r["red"],r["blue"]} == {a,b}]
            self.assertEqual({(r["red"],int(r["seed"])) for r in group},
                             {(p,s) for p in (a,b) for s in (7,19,31)})
            wins = [r for r in group if r["winner"] == a]
            self.assertEqual(int(row["wins"]),len(wins))
            self.assertEqual(int(row["losses"]),sum(r["winner"]==b for r in group))
            self.assertEqual(int(row["draws"]),0)
            for key, field, fn in (("mean_final_round","final_round",mean),
                                   ("median_final_round","final_round",median),
                                   ("mean_total_actions","actions",mean),
                                   ("mean_winner_actions","winner_actions",mean)):
                if wins:
                    self.assertEqual(float(row[key]),round(fn(int(r[field]) for r in wins),1))
                else:
                    self.assertEqual(row[key],"")
