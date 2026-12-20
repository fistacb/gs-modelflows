import json
from pathlib import Path
import tempfile
import unittest
from shared.themes import apply_theme


class ThemeTest(unittest.TestCase):
    def test_library(self):
        cfg = dict(parts=[dict(id="ear_L",color="#ABCDEF"),dict(id="eye")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"style.json"
            (path.parent/"lib.json").write_text(json.dumps({"ice":{"surface":"gem","material":"glass"}}))
            path.write_text(json.dumps(dict(library="lib.json",parts={"ear*":"ice"},
                                            palette={"abcdef":"ccaaff"})))
            changed = apply_theme(cfg,path)
            self.assertEqual(changed["parts"][0],dict(id="ear_L",surface="gem",material="glass",color="ccaaff"))
            self.assertEqual(changed["parts"][1],cfg["parts"][1])
            self.assertEqual(cfg["parts"][0],dict(id="ear_L",color="#ABCDEF"))
            for rules in [{"typo":"ice"},{"*":"missing"},{"*":{"bone":"wrong"}}]:
                path.write_text(json.dumps(dict(library="lib.json",parts=rules)))
                with self.assertRaises(ValueError):
                    apply_theme(cfg,path)
