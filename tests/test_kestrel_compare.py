import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from bots.rl.kestrel_bot.compare import copy_once, validate
from bots.rl.kestrel_bot.compare_status import rows


class ComparisonTests(unittest.TestCase):
    def test_bad_blocks_rejected(self):
        row=dict(device="cuda:0",steps=512,update=1,reward_mode="manual_v1",
                 continuation_limit=8192,loss=.23,reward_sum=0.,saved=True)
        validate([row],"manual_v1",1,1)
        for changed in (dict(device="cpu"),dict(loss=float("nan")),dict(update=2),
                        dict(saved=False),dict(reward_mode="control_v1")):
            with self.assertRaises(ValueError):
                validate([{**row,**changed}],"manual_v1",1,1)

    def test_checkpoint_and_partial_log(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            arm=root/"control_v1"
            arm.mkdir()
            src=arm/"metrics.jsonl"
            src.write_bytes(b'{"update":1}\n{"update":')
            self.assertEqual(rows(root,arm.name),[dict(update=1)])
            dest=arm/"snapshot"
            copy_once(src,dest)
            copy_once(src,dest)
            src.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                copy_once(src,dest)
            self.assertNotEqual(dest.read_bytes(),src.read_bytes())
