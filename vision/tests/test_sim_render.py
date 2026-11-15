"""Simulation line: seeded scenes, physical placement, camera agreement with the photos, exact labels, freezing."""
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_sim_scene as rss  # noqa: E402
import sim_camera_fit as fit  # noqa: E402
import sim_scene  # noqa: E402
import audit_sim_render  # noqa: E402
import detached_job  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class SamplerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = sim_scene.load_config(None)
        cls.sampler = sim_scene.SceneSampler(cls.cfg)

    def test_same_seed_same_scene(self):
        a = json.dumps(self.sampler.sample("train", 7), sort_keys=True)
        b = json.dumps(sim_scene.SceneSampler(self.cfg).sample("train", 7), sort_keys=True)
        self.assertEqual(a, b)
        self.assertNotEqual(a, json.dumps(self.sampler.sample("train", 8), sort_keys=True))
        self.assertNotEqual(sim_scene.scene_seed(1, "train", 0), sim_scene.scene_seed(1, "val", 0))

    def test_blocks_rest_inside_fence_without_interpenetration(self):
        contacts = 0
        for index in range(40):
            scene = self.sampler.sample("train", index)
            x0, x1, y0, y1 = scene["tray"]["fence_inner"]
            floor = scene["tray"]["plate_thickness"]
            prints = []
            for obj in scene["objects"]:
                tri = sim_scene.object_triangles(obj, self.sampler.meshes)
                v = tri.reshape(-1, 3)
                self.assertAlmostEqual(v[:, 2].min(), floor, places=6)
                self.assertGreaterEqual(v[:, 0].min(), x0)
                self.assertLessEqual(v[:, 0].max(), x1)
                self.assertGreaterEqual(v[:, 1].min(), y0)
                self.assertLessEqual(v[:, 1].max(), y1)
                fp = sim_scene.footprint(tri)
                stored = np.asarray(obj["footprint"])
                self.assertAlmostEqual(cv2.contourArea(fp.astype(np.float32)),
                                       cv2.contourArea(stored.astype(np.float32)), delta=0.5)
                np.testing.assert_allclose(fp.min(0), stored.min(0), atol=0.1)
                for other in prints:
                    gap = sim_scene.polygon_distance(fp, other)
                    self.assertTrue(gap > 0 or obj["contact"], "footprints overlap")
                contacts += obj["contact"]
                prints.append(fp)
        self.assertGreater(contacts, 0, "contact placements should occur")

    def test_distractors_do_not_touch_blocks_and_are_not_box_sized(self):
        seen = 0
        for index in range(120):
            scene = self.sampler.sample("train", index)
            prints = [np.asarray(o["footprint"]) for o in scene["objects"]]
            for item in scene["distractors"]:
                seen += 1
                self.assertIn(item["kind"], ("flat_box", "rod"))
                self.assertGreaterEqual(max(item["size"]), 70.0)       # never cube-like
                self.assertLessEqual(min(item["size"]), 50.0)
                fp = np.asarray(item["footprint"])
                for other in prints:
                    self.assertGreater(sim_scene.polygon_distance(fp, other), 0.0)
                prints.append(fp)
        self.assertGreater(seen, 0)

    def test_contact_blocks_touch(self):
        for index in range(60):
            scene = self.sampler.sample("train", index)
            for k, obj in enumerate(scene["objects"]):
                if obj["contact"]:
                    fp = np.asarray(obj["footprint"])
                    gaps = [sim_scene.polygon_distance(fp, np.asarray(o["footprint"])) for o in scene["objects"][:k]]
                    self.assertLessEqual(min(gaps), 1.0)
                    return
        self.fail("no contact placement found")

    def test_resting_faces_are_physical(self):
        faces = self.sampler.faces
        self.assertEqual(len(faces["cube"]), 6)
        self.assertEqual(len(faces["tetrahedron"]), 4)
        self.assertEqual(sum(f["end_face"] for f in faces["cylinder"]), 2)
        self.assertGreater(len(faces["cylinder"]), 2)          # lying on the curved side is allowed
        self.assertEqual(sum(f["end_face"] for f in faces["cone"]), 1)   # never stands on its apex
        for name in ("tri_prism", "pent_prism", "hex_prism"):
            sides = {3: 3, 5: 5, 6: 6}[{"tri_prism": 3, "pent_prism": 5, "hex_prism": 6}[name]]
            self.assertEqual(len(faces[name]), sides + 2)

    def test_poses_cover_upright_and_side(self):
        poses = {(o["name"], o["pose"]) for i in range(80) for o in self.sampler.sample("train", i)["objects"]}
        self.assertIn(("cylinder", "side"), poses)
        self.assertIn(("cylinder", "upright"), poses)
        self.assertIn(("cone", "side"), poses)

    def test_short_tray_keeps_far_side(self):
        tray = None
        for index in range(30):
            scene = self.sampler.sample("train", index)
            if scene["tray"]["variant"] == "tray_short":
                tray = scene["tray"]
                break
        self.assertIsNotNone(tray)
        self.assertEqual(tray["fence_inner"][0], sim_scene.TRAY_V1["fence_inner"][0])
        self.assertAlmostEqual(tray["fence_inner"][1], sim_scene.TRAY_V1["fence_inner"][1] - tray["near_cut_mm"])


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.family = sim_scene.load_camera_family(ROOT / sim_scene.DEFAULTS["camera_family"])

    def test_world_frame_matches_fit_frame(self):
        row = sim_scene.family_camera(self.family, 500.0)
        cam = sim_scene.camera_from_stl_params(row["center_stl_mm"], *[math.radians(row[k]) for k in
                                               ("yaw_deg", "pitch_deg", "roll_deg")], 500.0)
        stl = np.array([[41.5, 5, 298.5], [278.5, 5, 101.5], [10.5, 5, 41.0]])
        uv_world, _ = sim_scene.project(cam, stl @ sim_scene.STL_TO_WORLD.T)
        uv_stl, _ = fit.project_stl(np.asarray(row["center_stl_mm"]), *[math.radians(row[k]) for k in
                                    ("yaw_deg", "pitch_deg", "roll_deg")], 500.0, stl)
        np.testing.assert_allclose(uv_world, uv_stl, atol=1e-6)

    def test_family_reprojects_photo_landmarks(self):
        for f in (380.0, 500.0, 640.0):
            row = sim_scene.family_camera(self.family, f)
            cam = sim_scene.camera_from_stl_params(row["center_stl_mm"], *[math.radians(row[k]) for k in
                                                   ("yaw_deg", "pitch_deg", "roll_deg")], f)
            for world, pix, weight in fit.POINTS[:2]:
                uv, z = sim_scene.project(cam, np.asarray(world, float) @ sim_scene.STL_TO_WORLD.T)
                self.assertGreater(z[0], 0)
                self.assertLess(np.linalg.norm(uv[0] - pix), 8.0)

    def test_family_out_of_range_refused(self):
        with self.assertRaises(ValueError):
            sim_scene.family_camera(self.family, 5000.0)

    def test_zero_distortion_is_identity(self):
        cam = {"width": 64, "height": 48, "fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0}
        mx, my = rss.distortion_maps(cam, 0.0)
        v, u = np.mgrid[0:48, 0:64]
        np.testing.assert_allclose(mx, u, atol=1e-4)
        np.testing.assert_allclose(my, v, atol=1e-4)

    def test_silhouette_fills_overlapping_triangles(self):
        cam = sim_scene.camera_from_stl_params([294.5, 182.5, 200.9], math.radians(-1.6), math.radians(54.3),
                                               math.radians(0.9), 500.0)
        meshes = sim_scene.load_meshes()
        obj = {"name": "cube", "scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [160, -200, 5]}
        sil = sim_scene.silhouette(cam, sim_scene.object_triangles(obj, meshes))
        filled = sil.copy().astype(np.uint8)
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = np.zeros_like(filled)
        cv2.drawContours(hull, contours, -1, 1, -1)
        self.assertEqual(len(contours), 1)
        self.assertGreater(sil.sum() / hull.sum(), 0.995)    # a cube's silhouette is one convex blob


class LabelTest(unittest.TestCase):
    def test_single_blob_round_trip(self):
        mask = np.zeros((480, 640), bool)
        cv2.circle(mask.view(np.uint8), (300, 200), 40, 1, -1)
        poly, info = rss.instance_polygon(mask)
        recon = np.zeros((480, 640), np.uint8)
        cv2.fillPoly(recon, [np.rint(poly * [640, 480]).astype(np.int32)], 1)
        self.assertGreater((recon & mask).sum() / (recon | mask).sum(), 0.97)
        self.assertGreaterEqual(info["roundtrip_iou"], 0.97)

    def test_split_mask_rejects_scene(self):
        mask = np.zeros((480, 640), np.uint8)
        cv2.rectangle(mask, (100, 100), (160, 160), 1, -1)
        cv2.rectangle(mask, (200, 100), (250, 160), 1, -1)
        with self.assertRaises(rss.SceneRejected):
            rss.instance_polygon(mask.astype(bool))

    def test_hole_rejects_scene(self):
        mask = np.zeros((480, 640), np.uint8)
        cv2.rectangle(mask, (100, 100), (220, 220), 1, -1)
        cv2.rectangle(mask, (140, 140), (180, 180), 0, -1)
        with self.assertRaises(rss.SceneRejected):
            rss.instance_polygon(mask.astype(bool))

    def test_tiny_sliver_unlabelled(self):
        mask = np.zeros((480, 640), bool)
        mask[10:14, 10:20] = True
        poly, info = rss.instance_polygon(mask)
        self.assertIsNone(poly)
        self.assertEqual(info["dropped"], "too_small")


class FreezeTest(unittest.TestCase):
    def make(self, root: Path, statuses):
        cfg = {"splits": {"train": len(statuses)}}
        rss.write_lf(root / "generation_identity.json", json.dumps({"config": cfg}) + "\n")
        (root / "_records").mkdir()
        for split in ("train",):
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for i, status in enumerate(statuses):
            key = f"sim_train_{i:06d}"
            record = {"key": key, "split": "train", "scene_sha256": "x", "render": {"seconds": 1.0}}
            if status == "ok":
                image, label = root / f"images/train/{key}.jpg", root / f"labels/train/{key}.txt"
                image.write_bytes(bytes([i]) * 10)
                rss.write_lf(label, "1 0.1 0.1 0.2 0.1 0.2 0.2\n")
                record.update(status="ok", image=f"images/train/{key}.jpg", label=f"labels/train/{key}.txt",
                              image_sha256=rss.digest(image), label_sha256=rss.digest(label), classes=[1],
                              instances=[], camera_f_px=500.0, tray_variant="tray_v1")
            else:
                record.update(status="rejected", reason="test")
            rss.write_lf(root / "_records" / f"{key}.json", json.dumps(record) + "\n")

    def test_freeze_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root, ["ok", "rejected", "ok"])
            lock = rss.freeze(root)
            self.assertEqual(lock["images"], 2)
            self.assertEqual(len(lock["rejected_scenes"]), 1)
            self.assertFalse(lock["final_test_eligible"])
            rss.verify(root)
            rows = [json.loads(l) for l in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(r["group_id"] == r["key"] and not r["final_test_eligible"] for r in rows))
            (root / "labels/train/sim_train_000000.txt").write_text("2 0 0 1 0 1 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rss.verify(root)
            with self.assertRaises(FileExistsError):
                rss.freeze(root)

    def test_freeze_refuses_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root, ["ok", "ok"])
            (root / "_records" / "sim_train_000001.json").unlink()
            with self.assertRaises(ValueError):
                rss.freeze(root)


class IdentityTest(unittest.TestCase):
    RECIPE = {"version": 2, "config": {"splits": {"train": 2}}, "config_sha256": "c",
              "sim_scene_sha256": "s", "recipe_functions_sha256": "r", "camera_family_sha256": "f",
              "stl_sha256": {"cube": "x"}, "label_rules": {"min_visible_px": 60}, "tray_floor_index": 100}
    CPU = {"blender_script_sha256": "b1", "device": "OPTIX", "denoise_gpu": False, "workers": 1}
    GPU = {"blender_script_sha256": "b2", "device": "OPTIX", "denoise_gpu": True, "workers": 2}

    def test_backend_changes_add_revisions_recipe_changes_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(rss.open_identity(out, self.RECIPE, self.CPU), 0)
            self.assertEqual(rss.open_identity(out, self.RECIPE, self.CPU), 0)
            self.assertEqual(rss.open_identity(out, self.RECIPE, self.GPU), 1)
            identity = json.loads((out / "generation_identity.json").read_text(encoding="utf-8"))
            self.assertEqual([r["denoise_gpu"] for r in identity["render_revisions"]], [False, True])
            changed = {**self.RECIPE, "label_rules": {"min_visible_px": 10}}
            with self.assertRaises(ValueError):
                rss.open_identity(out, changed, self.GPU)
            with self.assertRaises(ValueError):
                rss.open_identity(out, {**self.RECIPE, "sim_scene_sha256": "other"}, self.GPU)

    def legacy(self, render_code_sha):
        return {"config": self.RECIPE["config"], "config_sha256": "old",
                "code_sha256": {"sim_scene.py": "s", "render_sim_scene.py": render_code_sha,
                                "blender_render_scenes.py": "b0", "sim_camera_fit.py": "z"},
                "camera_family_sha256": "f", "stl_sha256": {"cube": "x"}, "label_rules": {"min_visible_px": 60}}

    def test_legacy_directory_continues_only_with_verified_recipe(self):
        sha, recipe_hash = next(iter(rss.LEGACY_RECIPE_EQUIVALENT.items()))
        recipe = {**self.RECIPE, "recipe_functions_sha256": recipe_hash}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rss.write_lf(out / "generation_identity.json", json.dumps(self.legacy(sha)))
            self.assertEqual(rss.open_identity(out, recipe, self.GPU), 1)
            identity = json.loads((out / "generation_identity.json").read_text(encoding="utf-8"))
            self.assertEqual(identity["render_revisions"][0]["blender_script_sha256"], "b0")
            self.assertEqual(identity["migrated_from_v1"]["code_sha256"]["render_sim_scene.py"], sha)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rss.write_lf(out / "generation_identity.json", json.dumps(self.legacy("unknown")))
            with self.assertRaises(ValueError):
                rss.open_identity(out, recipe, self.GPU)

    def test_recipe_hash_tracks_only_recipe_functions(self):
        source = (ROOT / "vision/scripts/render_sim_scene.py").read_text(encoding="utf-8")
        base = rss.recipe_functions_sha256(source)
        self.assertEqual(base, rss.recipe_functions_sha256(source.replace("\n", "\r\n")))
        orchestration = source.replace('"""Run several Blender processes at once', '"""Run Blender processes at once')
        self.assertEqual(base, rss.recipe_functions_sha256(orchestration))
        recipe_edit = source.replace('rgb = rgb * (1 - post["vignette"] * r2)[..., None]',
                                     'rgb = rgb * (1 - 0.5 * post["vignette"] * r2)[..., None]')
        self.assertNotEqual(recipe_edit, source)
        self.assertNotEqual(base, rss.recipe_functions_sha256(recipe_edit))


class AuditTest(FreezeTest):
    def test_audit_counts_and_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make(root, ["ok", "rejected", "ok"])
            (root / "_render").mkdir()
            summary = audit_sim_render.audit(root, check_scenes=False)
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["status"], {"ok": 2, "rejected": 1})
            self.assertEqual((summary["ok_images"], summary["ok_labels"]), (2, 2))
            (root / "images/train/sim_train_000009.jpg").write_bytes(b"x")       # interrupted run leftover
            (root / "labels/train/sim_train_000000.txt").write_text("3 0 0 1 0 1 1\n", encoding="utf-8")
            summary = audit_sim_render.audit(root, check_scenes=False)
            self.assertFalse(summary["passed"])
            self.assertEqual(summary["orphans"], ["images/train/sim_train_000009.jpg"])
            self.assertTrue(any("label hash mismatch" in p for p in summary["problems"]))


class V2RecipeTest(unittest.TestCase):
    """Size grades, near-field items and depth of field (sim_render_v2)."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = sim_scene.load_config(ROOT / "vision/configs/sim/sim_render_v2.json")
        cls.sampler = sim_scene.SceneSampler(cls.cfg)
        cls.scenes = [cls.sampler.sample("train", i) for i in range(60)]

    def test_v1_config_draws_no_v2_fields(self):
        scene = sim_scene.SceneSampler(sim_scene.load_config(ROOT / "vision/configs/sim/sim_render_v1.json")).sample("train", 3)
        self.assertNotIn("near_field", scene)
        self.assertNotIn("dof", scene["post"])
        self.assertTrue(all("size_level" not in o for o in scene["objects"]))

    def test_size_grades_cover_all_four_and_scale_follows(self):
        seen = set()
        lo, hi = self.cfg["scale_jitter"]
        for scene in self.scenes:
            for o in scene["objects"]:
                seen.add(o["size_level"])
                self.assertGreaterEqual(o["scale"], o["size_level"] * lo - 1e-9)
                self.assertLessEqual(o["scale"], o["size_level"] * hi + 1e-9)
        self.assertEqual(seen, {1.0, 0.75, 0.5, 0.25})

    def test_near_field_enters_bottom_corners_and_never_meets_blocks(self):
        count = lifted = 0
        for scene in self.scenes:
            tray, cam = scene["tray"], scene["camera"]
            x0, x1, y0, y1 = tray["fence_inner"]
            g = tray["fence_thickness"] + 5
            fence = np.array([[x0 - g, y0 - g], [x1 + g, y0 - g], [x1 + g, y1 + g], [x0 - g, y1 + g]])
            solid = [np.asarray(o["footprint"]) for o in scene["objects"]] +                 [np.asarray(d["footprint"]) for d in scene["distractors"]]
            prints = []
            for item in scene["near_field"]:
                count += 1
                rx0, rx1, ry0, ry1 = sim_scene._near_field_rect(item)       # front edge = sampled pixel
                front = np.asarray(item["anchor"][:2]) +                     np.array([rx1 - item["reach_mm"], (ry0 + ry1) / 2]) @ sim_scene._yaw_matrix(item["yaw"])
                uv, z = sim_scene.project(cam, [[front[0], front[1], item["anchor"][2]]])
                self.assertGreater(z[0], 0)
                self.assertGreater(uv[0, 1], 0.79 * cam["height"])          # bottom corners of the image
                self.assertTrue(uv[0, 0] < 0.26 * cam["width"] or uv[0, 0] > 0.74 * cam["width"])
                fp = sim_scene.near_field_footprint(item)
                self.assertFalse(any(sim_scene.convex_overlap(fp, o) for o in solid + prints))
                if sim_scene.convex_overlap(fp, fence):                     # over the fence: clear of its top
                    self.assertGreaterEqual(item["anchor"][2], tray["plate_thickness"] + tray["fence_height"] + 10 - 1e-6)
                    lifted += 1
                prints.append(fp)
                self.assertLessEqual(item["anchor"][2], tray["plate_thickness"] + 45 + 1e-6)
        self.assertGreater(count, 10)
        self.assertGreater(lifted, 0)

    def test_small_block_round_trip_tolerates_boundary_loss(self):
        """Some 25%-size silhouettes miss the flat 0.97 round trip; the perimeter allowance accepts them."""
        strict = dict(rss.LABEL_RULES, roundtrip_boundary_px=0.0)
        found = 0
        for i in range(120):
            scene = self.sampler.sample("train", i)
            for o in scene["objects"]:
                if o["size_level"] != 0.25:
                    continue
                sil = rss.distorted_silhouette(scene["camera"], sim_scene.object_triangles(o, self.sampler.meshes),
                                               scene["post"]["k1"])
                if sil.sum() < 150:
                    continue
                try:
                    rss.instance_polygon(sil, strict)
                except rss.SceneRejected:
                    polygon, info = rss.instance_polygon(sil)
                    self.assertIsNotNone(polygon)
                    self.assertGreater(info["roundtrip_iou"], 0.9)
                    found += 1
            if found >= 2:
                break
        self.assertGreaterEqual(found, 2)

    def test_dof_blur_circle_matches_sampled_near_blur(self):
        for scene in self.scenes[:10]:
            dof, fx = scene["post"]["dof"], scene["camera"]["fx"]
            ref = self.cfg["depth_of_field"]["reference_mm"]
            coc = fx * dof["aperture_mm"] * abs(ref - dof["focus_mm"]) / (dof["focus_mm"] * ref)
            lo, hi = self.cfg["depth_of_field"]["near_coc_px"]
            self.assertTrue(lo - 1e-6 <= coc <= hi + 1e-6)

    def test_depth_of_field_sharp_at_focus_blurred_away(self):
        rng = np.random.default_rng(0)
        img = rng.random((60, 80, 3)).astype(np.float32)
        dof = {"focus_mm": 300.0, "aperture_mm": 3.0, "max_coc_px": 12.0}
        same = rss.depth_of_field(img, np.full((60, 80), 300.0, np.float32), 500.0, dof)
        self.assertLess(float(np.abs(same - img).max()), 1e-5)
        near = rss.depth_of_field(img, np.full((60, 80), 150.0, np.float32), 500.0, dof)   # c = 5 px
        self.assertLess(float(near.std()), 0.5 * float(img.std()))
        self.assertAlmostEqual(float(near.mean()), float(img.mean()), places=2)
        scene = {"key": "k", "seed": 1, "camera": {"fx": 500.0}, "post": {"dof": dof}}
        with self.assertRaises(ValueError):
            rss.post_process(img, np.zeros((60, 80), np.int32), scene, None)

    def test_text_digest_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, "a.py"), Path(tmp, "b.py")
            a.write_bytes(b"x = 1\ny = 2\n")
            b.write_bytes(b"x = 1\r\ny = 2\r\n")
            self.assertEqual(rss.text_digest(a), rss.text_digest(b))
            self.assertNotEqual(rss.digest(a), rss.digest(b))


class DetachedJobTest(unittest.TestCase):
    def test_alive_for_self_and_missing_pid(self):
        import os
        self.assertTrue(detached_job.alive(os.getpid()))
        self.assertFalse(detached_job.alive(2 ** 30))


if __name__ == "__main__":
    unittest.main()
