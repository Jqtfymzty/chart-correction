"""在仓库根目录执行 python -m unittest discover -s tests。只用内存数据，不载入模型。"""
import io
import re
import unittest
from collections import Counter
from copy import deepcopy
from PIL import Image

import formal_data as f


class FormalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = dict(f.plan())

    def test_domains_and_unique_mirrors(self):
        unique = set()
        for split, count in (("train", 336), ("dev", 100), ("test", 200)):
            rows = self.records[split]
            images, report = f.audit_rows(split, rows, unique)
            self.assertEqual(len(images), 4*count)
            self.assertEqual(len(rows["pairs"]), 3*count)
            self.assertEqual(sum(r["mirrors"] for r in report.values()), count//2)
            if split == "test":
                self.assertEqual({k: v["groups"] for k, v in report.items()}, {"id": 100, "ood": 100})
            else:
                self.assertEqual(list(report), ["id"])
        with self.assertRaises(ValueError):
            f.audit_rows("train", self.records["train"], unique)

    def test_disjoint_queries_and_prompt_balance(self):
        unseen = set()
        for split, rows in self.records.items():
            queries = Counter(tuple(sorted(s["query"])) for s in rows["sources"])
            self.assertEqual(set(queries.values()), {2})
            self.assertTrue(unseen.isdisjoint(queries))
            unseen.update(queries)
            for domain, n in f.SIZES[split].items():
                src = {s["group"]: s for s in rows["sources"] if s["domain"] == domain}
                edits = Counter(a["edited"] for a in rows["answers"] if a["group"] in src)
                self.assertEqual(edits, {"none": n, "X": n, "Y": n, "other": n})
                self.assertEqual(Counter(s["style"]["template"] for s in src.values()), {0: n//2, 1: n//2})

    def test_edit_extraction(self):
        for rows in self.records.values():
            prompts = {r["id"]: r["prompt"] for r in rows["requests"]}
            for a in rows["answers"]:
                matches = re.findall(r"勘误：仅将 ([A-Za-z]+) 的件数更正为 ([0-9]{2})，", prompts[a["id"]])
                self.assertEqual(matches, [(a["edit"][0], str(a["edit"][1]))] if a["edit"] else [])

    def test_tampering(self):
        for table, field in (("answers", "larger"), ("requests", "answer"), ("sources", "domain"),
                             ("pairs", "response"), ("pairs", "new_prompt"), ("pairs", "image")):
            with self.subTest(table=table, field=field):
                rows = deepcopy(self.records["dev"])
                rows[table][0][field] = "INVALID"
                with self.assertRaises(ValueError):
                    f.audit_rows("dev", rows, set())

    def test_render_extremes(self):
        styles = {(s["domain"], s["style"]["horizontal"]): s["style"]
                  for s in self.records["test"]["sources"]}
        self.assertEqual(len(styles), 4)
        for style in styles.values():
            output = io.BytesIO()
            f.draw_chart(output, dict(zip(f.NAMES, (10, 11, 15, 98, 99))), style)
            with Image.open(output) as im:
                self.assertEqual((im.format, im.size), ("PNG", (1200, 800)))
                im.verify()


if __name__ == "__main__":
    unittest.main()
