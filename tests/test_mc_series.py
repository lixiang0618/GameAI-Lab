import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from bots.search.monte_carlo_bot import series


class SeriesTests(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(len(set(series.JOBS)),10)
        for seed,seat in series.JOBS:
            self.assertIn((seed,3-seat),series.JOBS)

    def test_results(self):
        self.assertIsNone(series.summary([])["win_rate"])
        rows = [{"result":x} for x in ("win","draw","loss","win")]
        report = series.summary(rows)
        self.assertEqual((report["wins"],report["draws"],report["losses"]),(2,1,1))
        self.assertEqual(report["win_rate"],0.5)

    @patch.object(series, "guard", return_value=None)
    def test_resume_random_tie(self, guard):
        with TemporaryDirectory(dir=".") as directory, patch.object(series,"OUT",Path(directory)):
            def terminate(g,edge):
                g.game_over=True
                g.winner=g.current_player
                g.end_reason="elimination"
            with patch.object(series,"play",side_effect=terminate) as first:
                row=series.run_one(19,1,[])
                chosen=first.call_args.args[1]
            with (Path(directory)/"19-1.jsonl").open("ab") as f:
                f.write(b"[0,")
            with patch.object(series,"play",side_effect=terminate) as second, patch.object(
                    series.MonteCarloBot,"choose_action",side_effect=AssertionError):
                self.assertEqual(series.run_one(19,1,[]),row)
                self.assertEqual(second.call_args.args[1],chosen)
