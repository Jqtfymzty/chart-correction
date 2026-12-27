"""在仓库根目录执行 python -m unittest discover -s tests。"""

import json
import unittest

from score import evaluate


class ScoreTests(unittest.TestCase):
    def setUp(self):
        cases = [("original", 18, 23, "none"), ("flip", 29, 23, "X"),
                 ("preserve", 18, 20, "Y"), ("irrelevant", 18, 23, "other")]
        self.gold = [dict(id=str(i), group="g", condition=c, edited=e, x=x, y=y,
                          larger="X" if x > y else "Y") for i, (c, x, y, e) in enumerate(cases)]
        self.pred = [dict(id=a["id"], raw=json.dumps({k: a[k] for k in ("larger", "y", "x")}))
                     for a in self.gold]

    def test_perfect(self):
        s = evaluate(self.gold, self.pred[::-1])
        self.assertEqual((s["joint_accuracy"], s["group_accuracy"]), (1, 1))
        self.assertEqual(s["original_numbers_correct"]["group_accuracy"], 1)

    def test_copy_original(self):
        s = evaluate(self.gold, [dict(p, raw=self.pred[0]["raw"]) for p in self.pred])
        self.assertEqual((s["joint_accuracy"], s["group_accuracy"]), (0.5, 0))
        self.assertEqual(s["comparison_accuracy"], 0.75)
        self.assertEqual(s["by_condition"]["preserve"]["joint_accuracy"], 0)
        self.assertEqual(s["edited_fields"], {"n": 2, "accuracy": 0})
        self.assertEqual(s["unchanged_fields"], {"n": 4, "accuracy": 1})

    def test_missing(self):
        s = evaluate(self.gold, self.pred[1:])
        self.assertEqual((s["missing"], s["invalid"], s["joint_accuracy"]), (1, 0, 0.75))
        self.assertIsNone(s["original_numbers_correct"]["group_accuracy"])
        self.assertEqual(evaluate(self.gold, [])["group_accuracy"], 0)

    def test_invalid(self):
        for raw in ('{"x":18,"x":18,"y":23,"larger":"Y"}', '{"x":true,"y":23,"larger":"Y"}',
                    '{"x":18.0,"y":23,"larger":"Y"}', '{"x":18,"y":23,"larger":"Y","z":1}',
                    '{"x":18,"y":23,"larger":"y"}', '[]', 'null', '答案是 {}', None):
            with self.subTest(raw=raw):
                s = evaluate(self.gold, [dict(self.pred[0], raw=raw)] + self.pred[1:])
                self.assertEqual((s["invalid"], s["comparison_accuracy"]), (1, 0.75))

    def test_multiple_groups(self):
        extra = [dict(a, id="b" + a["id"], group="b") for a in self.gold]
        s = evaluate(self.gold + extra, self.pred)
        self.assertEqual(s["group_accuracy"], 0.5)
        self.assertEqual(s["original_numbers_correct"]["n_groups"], 1)

    def test_reject_conflicts(self):
        for pred in (self.pred * 2, [{"id": "unknown"}]):
            self.assertRaises(ValueError, evaluate, self.gold, pred)
        for gold in (self.gold * 2, self.gold[1:], [*self.gold[:3], dict(self.gold[3], edited="X")]):
            self.assertRaises(ValueError, evaluate, gold, [])


if __name__ == "__main__":
    unittest.main()
