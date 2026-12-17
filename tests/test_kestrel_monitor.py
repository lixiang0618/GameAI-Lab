import unittest
from bots.rl.kestrel_bot.monitor import events


class MonitorTest(unittest.TestCase):
    def test_ignore_practice_and_continuation(self):
        rows=[dict(steps=512,cut=True,age=4096,retained=True,continuation_limit=8192,
                   completed=[dict(finish=True,result="win",opponent="MediumBot")]),
              dict(steps=1024,cut=True,age=15,retained=False,
                   completed=[dict(finish=False,result="loss",opponent="K")])]
        self.assertEqual(events(rows),[[1024,"K","loss"]])

    def test_long_game_counted_once(self):
        r=dict(steps=8192,cut=True,age=8192,retained=False,continuation_limit=8192,
               opponents={"continued:K":1})
        self.assertEqual(events([r]),[[8192,"K","open"]])
        self.assertEqual(events([dict(r,cut=False)]),[])
