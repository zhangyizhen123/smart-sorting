"""Live demo: camera frames are split correctly, only the newest frame is recognised, the shown frame is saved."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import live_demo as ld  # noqa: E402


def jpeg(color=(200, 30, 30), size=(64, 48)):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, 'JPEG')
    return buf.getvalue()


def framed(data):
    return ld.MAGIC + struct.pack('>I', len(data)) + data


class FrameParserTest(unittest.TestCase):
    def test_frames_split_across_reads_and_after_noise(self):
        a, b = jpeg(), jpeg((0, 0, 255))
        stream = b'-- [I] maix camera started\n' + framed(a) + framed(b)
        parser = ld.FrameParser()
        got = []
        for i in range(0, len(stream), 7):          # tiny reads split MAGIC, length and body
            got += parser.feed(stream[i:i + 7])
        self.assertEqual(got, [a, b])
        self.assertEqual(parser.skipped, len(b'-- [I] maix camera started\n'))

    def test_bad_length_or_non_jpeg_body_resyncs_to_next_frame(self):
        good = jpeg()
        stream = ld.MAGIC + struct.pack('>I', ld.MAX_FRAME + 1) + framed(b'not a jpeg body') + framed(good)
        self.assertEqual(ld.FrameParser().feed(stream), [good])

    def test_incomplete_frame_waits_for_rest(self):
        good = jpeg()
        parser = ld.FrameParser()
        self.assertEqual(parser.feed(framed(good)[:-5]), [])
        self.assertEqual(parser.feed(framed(good)[-5:]), [good])


class LatestFrameTest(unittest.TestCase):
    def test_only_newest_frame_is_handed_out(self):
        frames = ld.LatestFrame()
        for data in (b'1', b'2', b'3'):
            frames.put(data)
        seq, data, _ = frames.wait_newer(0)
        self.assertEqual((seq, data), (3, b'3'))
        self.assertIsNone(frames.wait_newer(3, timeout=0.05))


class ModelChoiceTest(unittest.TestCase):
    def make_run(self, root, n, content=b'weights', recorded=None):
        run = root / 'runs' / 'experiments' / f'draft_boot_v{n}_train'
        (run / 'train' / 'weights').mkdir(parents=True)
        (run / 'train' / 'weights' / 'best.pt').write_bytes(content)
        digest = hashlib.sha256(content).hexdigest() if recorded is None else recorded
        (run / 'train_complete.json').write_text(json.dumps({'best_sha256': digest}), encoding='utf-8')
        return run / 'train' / 'weights' / 'best.pt'

    def test_newest_draft_by_number_not_name_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, 2)
            ten = self.make_run(root, 10)
            (root / 'runs' / 'experiments' / 'draft_boot_v11_train').mkdir()   # no weights yet
            self.assertEqual(ld.latest_draft_model(root), ten)

    def test_checkpoint_must_match_recorded_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = self.make_run(Path(tmp), 1, recorded='0' * 64)
            with self.assertRaises(ValueError):
                ld.verify_checkpoint(weights)
            weights.parent.parent.parent.joinpath('train_complete.json').unlink()
            self.assertEqual(ld.verify_checkpoint(weights), hashlib.sha256(b'weights').hexdigest())


class FakeRecogniser:
    def __init__(self):
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        time.sleep(0.05)
        return [{'class': 'cube', 'chinese': '正方体', 'confidence': 0.9, 'box': [1, 1, 5, 5], 'polygon': []},
                {'class': 'cube', 'chinese': '正方体', 'confidence': 0.8, 'box': [6, 6, 9, 9], 'polygon': []},
                {'class': 'cone', 'chinese': '圆锥体', 'confidence': 0.7, 'box': [2, 2, 4, 4], 'polygon': []}]


class DemoTest(unittest.TestCase):
    def test_busy_recogniser_skips_old_frames_and_saves_the_shown_one(self):
        demo = ld.Demo(FakeRecogniser(), 'test', {'checkpoint': 'x'})
        worker = threading.Thread(target=demo.recognise_forever, daemon=True)
        worker.start()
        frames = [jpeg((i * 20, 0, 0)) for i in range(10)]
        for data in frames:
            demo.frames.put(data)
            time.sleep(0.01)
        deadline = time.time() + 3
        while time.time() < deadline and (demo.result is None or demo.result['seq'] != 10):
            time.sleep(0.02)
        demo.stop.set()
        self.assertEqual(demo.result['seq'], 10)
        self.assertLess(demo.recognised, 10)
        self.assertEqual(demo.recognised + demo.skipped, 10)
        self.assertEqual(demo.result['summary'], [{'class': 'cube', 'chinese': '正方体', 'count': 2},
                                                  {'class': 'cone', 'chinese': '圆锥体', 'count': 1}])
        shown = min(demo.history)                    # an older frame still on a paused page
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ld, 'SAVE_ROOT', Path(tmp) / 'live'), \
                mock.patch.object(ld, 'ROOT', Path(tmp)):
            saved = Path(tmp) / demo.save(shown)['saved']
            record = json.loads(saved.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertEqual(saved.read_bytes(), frames[shown - 1])
            self.assertEqual(record['seq'], shown)
            self.assertEqual(record['image_sha256'], hashlib.sha256(frames[shown - 1]).hexdigest())
            with self.assertRaises(ValueError):
                demo.save(999)

    def test_history_keeps_only_recent_results(self):
        demo = ld.Demo(FakeRecogniser(), 'test', {})
        for seq in range(1, ld.HISTORY + 6):
            demo.history[seq] = {'seq': seq}
        demo.frames.put(jpeg())
        demo.frames.seq = ld.HISTORY + 6
        worker = threading.Thread(target=demo.recognise_forever, daemon=True)
        worker.start()
        deadline = time.time() + 3
        while time.time() < deadline and demo.result is None:
            time.sleep(0.02)
        demo.stop.set()
        self.assertEqual(len(demo.history), ld.HISTORY)
        self.assertIn(ld.HISTORY + 6, demo.history)


if __name__ == '__main__':
    unittest.main()
