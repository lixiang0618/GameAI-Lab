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

class ScoreboardTests(unittest.TestCase):
    def test_only_matched_seeds_at_shared_step(self):
        from bots.rl.kestrel_bot.scoreboard import matched,ARMS
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            games=[dict(opponent=b,seed=s,seat=p,result="win")
                   for b in ("AdvancedBot","MasterBot") for s in range(54001,54005) for p in (1,2)]
            report=dict(board="valley",mode="progress",limit=4096,steps=123,games=games)
            for arm in ARMS:
                self.assertFalse(matched(root,"progress"))
                folder=root/"compare-1-2"/arm
                folder.mkdir(parents=True)
                path=folder/"progress-123-4096.json"
                path.write_text(json.dumps(report))
            self.assertEqual(set(matched(root,"progress")),{123})
            games[-1]["seed"]=2000
            path.write_text(json.dumps(report))
            self.assertFalse(matched(root,"progress"))

    def test_extended_replaces_only_complete_set_of_unfinished_games(self):
        from bots.rl.kestrel_bot.scoreboard import matched,ARMS
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            games=[dict(opponent=b,seed=s,seat=p,result="win")
                   for b in ("AdvancedBot","MasterBot") for s in range(54001,54005) for p in (1,2)]
            games[0]["result"]="open"
            report=dict(board="valley",mode="progress",limit=4096,steps=123,games=games)
            for arm in ARMS:
                folder=root/"compare-1-2"/arm
                folder.mkdir(parents=True)
                path=folder/"progress-123-4096.json"
                path.write_text(json.dumps(report))
                ext=folder/"extended-progress-123-4096-8192.json"
                extra=dict(source=path.name,steps=123,limit=8192,games=[dict(games[0],result="loss")])
                ext.write_text(json.dumps(extra))
            self.assertEqual(matched(root,"progress",True)[123][arm]["AdvancedBot",54001,1],"loss")
            self.assertEqual(matched(root,"progress")[123][arm]["AdvancedBot",54001,1],"open")
            for bad in ([],extra["games"]*2,[games[-1]]):
                ext.write_text(json.dumps(dict(extra,games=bad)))
                self.assertFalse(matched(root,"progress",True))

class ExtensionResumeTests(unittest.TestCase):
    def test_validate_existing_prefix(self):
        from bots.rl.kestrel_bot.extend import resume
        old=dict(seed=17,seat=2,opponent="K",decisions=4096,checkpoints=[{"own":12}])
        new=dict(old,decisions=5700)
        data=dict(source="abc",steps=10,limit=8192,games=[new])
        self.assertEqual(resume(data,"abc",10,8192,[old]),[new])
        for change in (dict(seat=1),dict(checkpoints=[]),dict(decisions=4096)):
            with self.assertRaises(ValueError):
                resume(dict(data,games=[dict(new,**change)]),"abc",10,8192,[old])

class DuelResumeTests(unittest.TestCase):
    def test_reject_unpaired_or_different_checkpoint(self):
        from bots.rl.kestrel_bot.duel import completed_prefix
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"run.partial"
            settings=dict(candidate="a",reference="b")
            sequence=[(5,1),(5,2)]
            self.assertEqual(completed_prefix(path,settings,sequence),[])
            games=[dict(seed=5,seat=1,result="loss")]
            path.write_text(json.dumps(dict(**settings,games=games)))
            self.assertEqual(completed_prefix(path,settings,sequence),games)
            with self.assertRaises(ValueError):
                completed_prefix(path,settings,sequence[::-1])
            with self.assertRaises(ValueError):
                completed_prefix(path,dict(settings,candidate="c"),sequence)
