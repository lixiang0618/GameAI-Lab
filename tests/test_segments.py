import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from decision_space.segments import Queue, unpack, usage, DISK
from decision_space.window import Window


class CompactSearch(unittest.TestCase):
    def test_exact_queue(self):
        q = Queue(4)
        for i in range(12):
            self.assertEqual(q.put(i), i)
        for i in reversed(range(12)):
            self.assertEqual(q.put(i), i)
        self.assertEqual(unpack(0x123456780123abcd), [0x1234,0x5678,0x123,0xabcd])

    def test_window_collision_and_release(self):
        w = Window(0)
        self.assertEqual([w.put(k) for k in (10,10,11,10,-1)], [0,0,1,2,-1])
        for k in range(9000):
            w.append(k)
        self.assertEqual([w.pop() for _ in range(3)], [10,11,10])
        self.assertEqual([w.pop() for _ in range(9000)],list(range(9000)))
        self.assertEqual(len(w.queue),1)

    def test_disk_counts_partial_and_subdirs(self):
        self.assertEqual(DISK,200_000_000)
        with TemporaryDirectory() as d, patch('decision_space.segments.OUTPUT',Path(d)):
            before = usage()
            folder = Path(d)/"log"
            folder.mkdir()
            (folder/"seg.partial").write_bytes(b"x"*4100)
            self.assertEqual(usage()-before,8192)
