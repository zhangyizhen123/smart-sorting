import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vision.runtime.color import (
    COLOR_NAMES,
    ColorPrototypeClassifier,
    rgb_to_lab,
    trimmed_lab_summary,
    white_balance_gains,
)
from vision.scripts import color_prototypes as cp

# Measured on train_s02 (2026-11-29): lit cobalt-blue cylinder, lit purple
# tetrahedron, and the same cobalt cylinder in the shaded back of the tray.
QING = (29.92, 23.02, -49.01)
PURPLE = (32.7, 18.39, -31.46)
SHADED_QING = (24.07, 9.86, -26.72)


class ClassifierExtensionTests(unittest.TestCase):
    def test_default_weights_match_plain_lab_distance(self) -> None:
        classifier = ColorPrototypeClassifier({"qing": QING, "purple": PURPLE}, allow_partial=True)
        a, b = (50.0, 10.0, -20.0), (40.0, -5.0, 30.0)
        self.assertAlmostEqual(classifier.distance(a, b), float(np.linalg.norm(np.subtract(a, b))), places=9)

    def test_low_chroma_weight_lets_hue_resolve_shaded_blue(self) -> None:
        plain = ColorPrototypeClassifier({"qing": QING, "purple": PURPLE}, 40, 0, allow_partial=True)
        self.assertEqual(plain.classify_lab(SHADED_QING).name, "purple")
        hue = ColorPrototypeClassifier({"qing": QING, "purple": PURPLE}, 40, 0,
                                       lightness_weight=0.5, chroma_weight=0.15, allow_partial=True)
        self.assertEqual(hue.classify_lab(SHADED_QING).name, "qing")
        # The fitted config (chroma 0.3, margin 3) abstains instead of answering wrongly.
        fitted = ColorPrototypeClassifier({"qing": QING, "purple": PURPLE}, 14.2, 3.0,
                                          lightness_weight=0.5, chroma_weight=0.3, allow_partial=True)
        self.assertIsNone(fitted.classify_lab(SHADED_QING))

    def test_partial_prototypes_need_explicit_flag(self) -> None:
        with self.assertRaises(ValueError):
            ColorPrototypeClassifier({"qing": QING, "purple": PURPLE})
        classifier = ColorPrototypeClassifier({"qing": QING, "purple": PURPLE}, allow_partial=True)
        self.assertIn("white", classifier.missing)
        with self.assertRaises(ValueError):
            ColorPrototypeClassifier({"qing": QING, "teal": PURPLE}, allow_partial=True)

    def test_trimmed_summary_drops_shadow_and_highlight(self) -> None:
        body = [(50.0, 10.0, 10.0)] * 15
        shadow = [(5.0, 0.0, 0.0)] * 3
        glare = [(99.0, 0.0, 0.0)] * 2
        self.assertEqual(trimmed_lab_summary(body + shadow + glare), (50.0, 10.0, 10.0))

    def test_white_balance_gains_neutralise_reference(self) -> None:
        gains = white_balance_gains([(200.0, 180.0, 160.0)] * 5)
        self.assertAlmostEqual(200.0 * gains[0], 180.0)
        self.assertAlmostEqual(160.0 * gains[2], 180.0)
        self.assertEqual(gains[1], 1.0)

    def test_from_json_reads_fitted_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "colors.json"
            path.write_text(json.dumps({
                "partial": True, "summary": "trimmed", "lightness_weight": 0.5, "chroma_weight": 0.3,
                "max_distance": 14.0, "min_margin": 3.0,
                "lab_prototypes": {"qing": QING, "purple": PURPLE},
            }), encoding="utf-8")
            classifier = ColorPrototypeClassifier.from_json(path)
        self.assertEqual((classifier.summary, classifier.lightness_weight, classifier.chroma_weight), ("trimmed", 0.5, 0.3))
        self.assertEqual(set(classifier.prototypes), {"qing", "purple"})

    def test_full_template_still_loads(self) -> None:
        root = Path(__file__).resolve().parents[1]
        classifier = ColorPrototypeClassifier.from_json(root / "configs" / "colors.example.json")
        self.assertEqual(tuple(classifier.prototypes), COLOR_NAMES)


class ToolTests(unittest.TestCase):
    def test_vectorised_lab_matches_runtime(self) -> None:
        samples = np.array([[245, 245, 245], [30, 70, 180], [220, 20, 30], [15, 15, 15]], dtype=float)
        for rgb, lab in zip(samples, cp.rgb_to_lab_array(samples)):
            np.testing.assert_allclose(lab, rgb_to_lab(tuple(rgb)), atol=1e-9)

    def test_kmeans_is_deterministic_and_separates_blobs(self) -> None:
        rng = np.random.default_rng(1)
        points = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(30, 1, (20, 3))])
        labels_a, _ = cp.kmeans(points, 2, seed=3)
        labels_b, _ = cp.kmeans(points, 2, seed=3)
        np.testing.assert_array_equal(labels_a, labels_b)
        self.assertEqual(len(set(labels_a[:20])), 1)
        self.assertNotEqual(labels_a[0], labels_a[-1])

    def test_leave_one_image_out_and_confusion(self) -> None:
        rows = []
        for image in range(4):
            rows.append({"id": f"g{image}", "image": f"{image}.jpg", "color": "green", "L": 45 + image, "a": -45.0, "b": 34.0})
            rows.append({"id": f"y{image}", "image": f"{image}.jpg", "color": "yellow", "L": 64 - image, "a": -10.0, "b": 66.0})
        predicted = cp.leave_one_image_out(rows, 0.5, 20.0, 3.0)
        result = cp.confusion([r["color"] for r in rows], predicted)
        self.assertEqual((result["correct"], result["wrong"], result["rejected"]), (8, 0, 0))
        self.assertEqual(result["matrix"]["green"]["green"], 4)

    def test_extract_from_reviewed_session(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session, images = root / "s", root / "raw"
            for sub in ("reviews", "drafts"):
                (session / sub).mkdir(parents=True)
            images.mkdir()
            image = np.full((120, 160, 3), 235, np.uint8)
            image[20:80, 30:90] = (40, 180, 30)  # BGR green block
            cv2.imwrite(str(images / "x_0001.png"), image)
            contour = [[30, 20], [89, 20], [89, 79], [30, 79]]
            (session / "drafts" / "x_0001.json").write_text(json.dumps({"instances": [
                {"id": "x_0001_01", "masks": {"sam": {"contour": contour}}},
            ]}), encoding="utf-8")
            (session / "reviews" / "x_0001.json").write_text(json.dumps({
                "image": "x_0001.png", "status": "approved", "instances": [
                    {"id": "x_0001_01", "class_name": "cube", "mask": "sam"},
                    {"id": "x_0001_02", "class_name": "not_block"},
                ]}), encoding="utf-8")
            rows = cp.extract_features(session, images, erode_px=3)
        self.assertEqual(len(rows), 1)
        expected = rgb_to_lab((30.0, 180.0, 40.0))
        self.assertAlmostEqual(rows[0]["a"], expected[1], places=1)
        self.assertLess(rows[0]["pixels"], 60 * 60)


if __name__ == "__main__":
    unittest.main()
