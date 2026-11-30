import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import import_capture as ic  # noqa: E402


class MergeTest(unittest.TestCase):
    def test_add_skip_and_retake(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            staged, raw = d / "staged", d / "raw"
            staged.mkdir()
            (staged / "eval_s03_0001.jpg").write_bytes(b"a")
            (staged / "eval_s03_0002.jpg").write_bytes(b"b")
            (staged / "session.json").write_text(json.dumps({"width": 640, "height": 480, "camera": {"wb_gain": [1, 0, 0, 1]},
                "images": [{"file": "eval_s03_0001.jpg", "scene": "空盘", "blocks": []}]}), encoding="utf-8")
            self.assertEqual(ic.merge("eval_s03", staged, raw)["added"], 2)
            self.assertEqual(ic.merge("eval_s03", staged, raw)["added"], 0)
            (staged / "eval_s03_0002.jpg").write_bytes(b"c")
            s = ic.merge("eval_s03", staged, raw)
            self.assertEqual((s["added"], s["retaken"], s["photos"]), (0, 1, 2))
            m = json.loads((raw / "eval_s03.manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["group"], "tray_small_v1")
            self.assertEqual(m["images"][0]["scene"], "空盘")
            self.assertTrue(m["images"][1]["retaken"])
            self.assertEqual((raw / "eval_s03" / "eval_s03_0002.jpg").read_bytes(), b"c")


if __name__ == "__main__":
    unittest.main()
