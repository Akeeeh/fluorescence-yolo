from pathlib import Path
import tempfile
import unittest

import numpy as np

from prepare import read_manifest, prepare, polygons, raster, split_people, scale_report
from run import dataset, stats
from smoke import fake_data


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.manifest = fake_data(self.base/"input")
        self.rows = read_manifest(self.manifest)

    def test_split(self):
        report = split_people(self.rows)
        self.assertEqual([r["people"] for r in report.values()], [5,1,1])
        assignments = [(r["person_id"],r["split"]) for r in self.rows]
        self.assertEqual(len(set(assignments)), 7)
        again = read_manifest(self.manifest)
        split_people(again)
        self.assertEqual(assignments, [(r["person_id"],r["split"]) for r in again])

    def test_manual_leak(self):
        split_people(self.rows)
        self.rows[0]["split"] = "test" if self.rows[0]["split"] != "test" else "val"
        with self.assertRaisesRegex(ValueError,"跨集合"):
            split_people(self.rows)

    def test_missing(self):
        self.rows[0]["label"].unlink()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest)

    def test_positive_empty(self):
        self.rows[1]["label"].write_text("")
        with self.assertRaisesRegex(ValueError,"复核结论"):
            read_manifest(self.manifest)

    def test_unreviewed(self):
        txt = self.manifest.read_text(encoding="utf8")
        self.manifest.write_text(txt.replace("negative","pending",1),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"待复核"):
            read_manifest(self.manifest)

    def test_duplicate(self):
        self.rows[1]["image"].write_bytes(self.rows[0]["image"].read_bytes())
        with self.assertRaisesRegex(ValueError,"重复图像"):
            read_manifest(self.manifest)

    def test_malformed(self):
        p = self.base/"bad.txt"
        for line in ["0 .1 .2 .3 .4","0 0 0 nan 0 1 1","1 0 0 1 0 1 1",
                     "0 0 0 0 0 0 0","0 0 0 1 0 1 1.1"]:
            p.write_text(line)
            with self.assertRaises(ValueError):
                polygons(p)

    def test_overlapping_masks(self):
        shape = np.array([[0,0],[1,0],[1,1],[0,1]])
        self.assertEqual(int(raster([shape,shape],80,30).sum()),2400)
        self.assertFalse(raster([],80,30).any())

    def test_metric(self):
        data = [dict(tp=3,fp=0,fn=2,dice=0.75), dict(tp=0,fp=1,fn=0,dice=None)]
        self.assertAlmostEqual(stats(data)["micro_iou"],0.5)
        self.assertEqual(stats(data)["negative_image_fp_rate"],1)
        self.assertIsNone(stats([])["micro_dice"])
        self.assertIsNone(stats(data[:1])["negative_image_fp_rate"])

    def test_prepare_and_hash(self):
        dst = self.base/"prepared"
        report = prepare(self.manifest,dst)
        self.assertEqual(len(dataset(dst,"val")),2)
        self.assertTrue(report["train_scale_estimate"]["640"]["objects"])
        with self.assertRaises(ValueError):
            prepare(self.manifest,dst)
        next((dst/"val"/"labels").glob("*.txt")).write_text("changed")
        with self.assertRaisesRegex(ValueError,"变更"):
            dataset(dst,"train")

    def test_training_only_scale(self):
        split_people(self.rows)
        for r in self.rows:
            if r["split"] != "train":
                r["label"].unlink()
        stat = scale_report(self.rows,[320,640,960])
        self.assertGreater(stat["320"]["short_lt_8px"],stat["960"]["short_lt_8px"])


if __name__ == "__main__":
    unittest.main()
