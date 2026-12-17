import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
from bots.rl.kestrel_bot.audit import audit


class ArchiveTests(unittest.TestCase):
    def test_gaps_and_duplicates(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            path=root/"league/abc/step512.pt"
            path.parent.mkdir(parents=True)
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("model/data.pkl","sample")
            row=json.dumps(dict(update=1,steps=512,archive="league/abc/step512.pt"))+"\n"
            log=root/"metrics.jsonl"
            log.write_text(row)
            self.assertEqual(len(audit(root,"abc",1,1)),1)
            with self.assertRaises(ValueError):
                audit(root,"abc",1,2)
            log.write_text(row+row)
            with self.assertRaises(ValueError):
                audit(root,"abc",1,1)
