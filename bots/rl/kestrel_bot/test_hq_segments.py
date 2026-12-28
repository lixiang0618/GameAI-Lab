import unittest
from hq_segments import annotate


def part(n, age):
    return dict(segment=dict(steps=n), age=age, completed=[])


class Coverage(unittest.TestCase):
    def test_split(self):
        a, b = part(2, 2), part(4, 4)
        a["completed"] = [part(2, 514)]
        annotate([a, b], [False, True, True, True, False, False, False, False], 4)
        self.assertEqual(a["completed"][0]["hq_first_in_segment"], 514)
        self.assertEqual((a["hq_frames"], a["hq_first_in_segment"]), (2, 1))
        self.assertIsNone(b["hq_first_in_segment"])

    def test_exact_end(self):
        lane = dict(segment=None, completed=[part(2, 2)])
        annotate([lane], [True, False], 2)
        self.assertEqual(lane["completed"][0]["hq_frames"], 1)
        with self.assertRaises(ValueError):
            annotate([lane], [True]*3, 3)
