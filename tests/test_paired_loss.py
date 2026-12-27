"""仅用微型随机张量检验损失，不载入模型。"""
import math
import unittest

import torch
from torch.nn import functional as F

from paired_loss import paired_loss


class TestPairedLoss(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(198)
        self.z = torch.randn(4, 11, 13, generator=rng, requires_grad=True)
        self.y = torch.full((4, 11), -100)
        self.f = torch.zeros_like(self.y)
        self.offsets = (2, 4, 3, 1)
        for i, start in enumerate(self.offsets):
            self.y[i, start:start + 6] = torch.tensor([4, 5, 1, 6, 7, 8])
            tags = [1, 1, 0, 2, 0, 3] if i < 2 else [1, 0, 2, 2, 0, 3]
            self.f[i, start:start + 6] = torch.tensor(tags)

    def test_sft_shift_and_ignore(self):
        loss, sft, js = paired_loss(self.z, self.y, self.f)
        expected = F.cross_entropy(self.z[:, :-1].transpose(1, 2), self.y[:, 1:])
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(loss, sft)
        self.assertEqual(js.item(), 0)
        loss.backward()
        torch.testing.assert_close(self.z.grad[:, :-1].abs().sum(-1) > 0, self.y[:, 1:] != -100)
        self.assertEqual(self.z.grad[:, -1].abs().sum().item(), 0)

    def test_js_matches_independent_calculation(self):
        for mode, keys in (("xy", (1, 2)), ("larger", (3,))):
            loss, sft, js = paired_loss(self.z, self.y, self.f, js_weight=0.7, mode=mode)
            ref = []
            for i in (0, 2):
                for key in keys:
                    # 独立用概率和熵计算 JS，检验移位、配对和归一化。
                    p, q = [self.z[r, :-1][self.f[r, 1:] == key].double().softmax(-1)
                            for r in (i, i + 1)]
                    def entropy(x):
                        return -(x * x.log()).sum(-1).mean()
                    ref.append(entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2)
            torch.testing.assert_close(js, torch.stack(ref).mean().float())
            torch.testing.assert_close(loss, sft + 0.7 * js)
            grad, = torch.autograd.grad(js, self.z)
            active = torch.isin(self.f[:, 1:], torch.tensor(keys))
            torch.testing.assert_close(grad[:, :-1].abs().sum(-1) > 0, active)
            self.assertTrue(torch.isfinite(grad).all())

    def test_identical_and_extreme_logits(self):
        z = torch.zeros_like(self.z, dtype=torch.float16)
        self.assertAlmostEqual(paired_loss(z, self.y, self.f, js_weight=1)[2].item(), 0)
        z[::2, :, 0], z[1::2, :, 1] = 60000, 60000
        loss, _, js = paired_loss(z.requires_grad_(), self.y, self.f, js_weight=1)
        self.assertAlmostEqual(js.item(), math.log(2), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_reject_misaligned_pairs(self):
        for index, token, tag in [((1, 4), 9, 1), ((1, 5), 5, 0), ((0, 1), -100, 1),
                                  ((0, 2), 4, 4), ((1, 7), 6, 0), ((1, 8), 7, 1)]:
            y, f = self.y.clone(), self.f.clone()
            y[index], f[index] = token, tag
            with self.subTest(index=index), self.assertRaises(ValueError):
                paired_loss(self.z, y, f, js_weight=1)
        with self.assertRaises(ValueError):
            paired_loss(self.z[:3], self.y[:3], self.f[:3])
        with self.assertRaises(ValueError):
            paired_loss(self.z, self.y, self.f, js_weight=-1)


if __name__ == "__main__":
    unittest.main()
