import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_mixed_suite as bm  # noqa: E402


def make(root, name, n, split='train', manifest=True):
    rows = []
    for i in range(n):
        image = root / name / 'images' / split / f'{name}_{i}.jpg'
        label = root / name / 'labels' / split / f'{name}_{i}.txt'
        image.parent.mkdir(parents=True, exist_ok=True); label.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f'{name}{i}'.encode()); label.write_text('0 0.1 0.1 0.2 0.1 0.2 0.2\n')
        rows.append({'image': f'images/{split}/{name}_{i}.jpg', 'split': split, 'group_id': name,
                     'image_sha256': bm.sha256(image)})
    if manifest:
        (root / name / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


class BuildMixedSuiteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        make(self.root, 'sim', 20, manifest=False)
        make(self.root, 'real', 3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sampling_repeats_and_manifest(self):
        s = bm.build(self.root, 'mix', ['sim:train:5:1', 'real:train:all:4'], 'real:train', 7)
        self.assertEqual((s['train_entries'], s['distinct_train_images'], s['val_images']), (17, 8, 3))
        lines = (self.root / 'mix/train.txt').read_text().splitlines()
        self.assertEqual(sum('real_' in l for l in lines), 12)
        rows = [json.loads(l) for l in (self.root / 'mix/manifest.jsonl').read_text().splitlines()]
        self.assertEqual({r['group_id'] for r in rows}, {'sim', 'real'})
        again = bm.build(self.root, 'mix2', ['sim:train:5:1', 'real:train:all:4'], 'real:train', 7)
        self.assertEqual(lines, (self.root / 'mix2/train.txt').read_text().splitlines())   # same seed, same pick

    def test_refuses_tampered_image_existing_output_and_bad_spec(self):
        (self.root / 'real/images/train/real_0.jpg').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            bm.build(self.root, 'mix', ['real:train:all:1'], 'real:train', 1)
        (self.root / 'out').mkdir()
        with self.assertRaises(FileExistsError):
            bm.build(self.root, 'out', ['sim:train:all:1'], 'sim:train', 1)
        with self.assertRaises(ValueError):
            bm.parse_source('sim:train:5')


if __name__ == '__main__':
    unittest.main()
