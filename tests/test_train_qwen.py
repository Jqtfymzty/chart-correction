"""纯 CPU 接口与梯度测试。用模拟分词器和微型线性层，不下载权重或读取测试集。"""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import re
import tempfile
from PIL import Image
from types import SimpleNamespace
import unittest

import torch

import train_qwen as cli


CONFIG = SimpleNamespace(image_token_id=131, vision_start_token_id=130,
                         vision_end_token_id=132, vision_config=SimpleNamespace(spatial_merge_size=2))


class TinyTokenizer:
    eos_token_id = 129

    def __call__(self, text, *, return_offsets_mapping, add_special_tokens):
        assert return_offsets_mapping and not add_special_tokens
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class TinyProcessor:
    tokenizer = TinyTokenizer()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert len(messages) == 1 and messages[0]["role"] == "user"
        image, prompt = messages[0]["content"]
        assert image["type"] == "image"
        return prompt["text"]

    def __call__(self, text, images, **kwargs):
        self.prompts = text
        assert len(images) == 2 and all(im.mode == "RGB" for im in images)
        ids = torch.tensor([[130, 131, 131, 132, 3, 4], [0, 0, 130, 131, 132, 5]])
        return dict(input_ids=ids, attention_mask=(ids != 0).long(),
                    image_grid_thw=torch.tensor([[1, 2, 4], [1, 2, 2]]), pixel_values=torch.ones(12, 3))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(2, 140)

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw,
                use_cache, return_dict, logits_to_keep):
        assert not use_cache and return_dict
        assert pixel_values.shape[0] == image_grid_thw.prod(1).sum()
        x = torch.stack([input_ids / 140, attention_mask.cumsum(1) / 35], dim=-1)
        return SimpleNamespace(logits=self.head(x[:, -logits_to_keep:]))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.pairs = cls.root / "pairs.jsonl"
        for name, color in [("before.png", "white"), ("after.png", "grey")]:
            Image.new("RGB", (24, 20), color).save(cls.root / name)
        with cls.pairs.open("w", encoding="utf-8") as out:
            for i in range(3):
                example = dict(id=f"id{i}", group=f"g{i}", image="before.png", redrawn="after.png",
                               prompt="Use the correction", new_prompt="Read the new chart",
                               response='{"x":78,"y":83,"larger":"Y"}')
                print(json.dumps(example), file=out)
        cls.rows = cli.read_pairs(cls.pairs)

    def test_masks_and_prefix(self):
        row = self.rows[0]
        processor = TinyProcessor()
        data, labels, tags = cli.encode_pair(row, processor, CONFIG)
        self.assertEqual(processor.prompts, [row["prompt"], row["new_prompt"]])
        self.assertTrue((labels[:, 0] == -100).all())
        self.assertTrue((labels[:, -1] == processor.tokenizer.eos_token_id).all())
        self.assertTrue((tags[:, [0, -1]] == 0).all())
        self.assertEqual(data["attention_mask"][1].tolist()[:3], [0, 0, 1])
        self.assertTrue((data["attention_mask"][:, 6:] == 1).all())
        torch.testing.assert_close(data["input_ids"][:, 6:], labels[:, 1:])
        answer = json.loads(row["response"])
        for tag, key in enumerate(("x", "y", "larger"), 1):
            for ids, marks in zip(labels, tags):
                self.assertEqual(processor.tokenizer.decode(ids[marks == tag].tolist()), str(answer[key]))

    def test_logit_slicing_matches_full_loss(self):
        data, labels, tags = cli.encode_pair(self.rows[0], TinyProcessor(), CONFIG)
        full = torch.randn(2, data["input_ids"].shape[1], 140)
        long_labels = torch.nn.functional.pad(labels, (5, 0), value=-100)
        long_tags = torch.nn.functional.pad(tags, (5, 0))
        for mode in ("xy", "larger"):
            expected = cli.paired_loss(full, long_labels, long_tags, js_weight=1, mode=mode)
            sliced = cli.paired_loss(full[:, -labels.size(1):], labels, tags, js_weight=1, mode=mode)
            torch.testing.assert_close(sliced, expected)

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            cli.answer_tokens(TinyTokenizer(), '{"x":33,"y":24,"larger":"Y"}')
        bad = SimpleNamespace(**{**vars(CONFIG), "image_token_id": 199})
        with self.assertRaisesRegex(ValueError, "占位符"):
            cli.encode_pair(self.rows[0], TinyProcessor(), bad)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parse_args(["--model-dir", str(self.root), "--train-pairs", str(self.pairs),
                            "--out", str(self.root), "--mode", "xy"])

    def test_lora_targets(self):
        for proj in ("q", "k", "v", "o"):
            name = f"model.language_model.layers.13.self_attn.{proj}_proj"
            self.assertIsNotNone(re.fullmatch(cli.TARGETS, name))
        for name in ("model.visual.blocks.1.attn.qkv", "model.visual.layers.1.self_attn.q_proj",
                     "model.language_model.layers.1.mlp.up_proj", "lm_head"):
            self.assertIsNone(re.fullmatch(cli.TARGETS, name))

    def test_training_modes_and_accumulation(self):
        order = []
        for mode in ("sft", "xy", "larger"):
            args = SimpleNamespace(mode=mode, seed=4, epochs=2, grad_accum=2, lr=1e-3,
                                   max_steps=2, js_weight=1.0)
            model, stream = TinyModel(), io.StringIO()
            before = model.head.weight.detach().clone()
            counts = cli.train(model, TinyProcessor(), CONFIG, self.rows[:3], args,
                               torch.device("cpu"), stream)
            records = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(counts, (2, 3))
            self.assertFalse(torch.equal(before, model.head.weight))
            order.append([r["pair_ids"] for r in records])
            self.assertEqual(list(map(len, order[-1])), [2, 1])
            for r in records:
                self.assertGreater(r["grad_norm"], 0)
                self.assertEqual(r["js"] == 0, mode == "sft")
                self.assertAlmostEqual(r["loss"], r["sft"] + r["js"], places=5)
        self.assertEqual(order[0], order[1])
        self.assertEqual(order[0], order[2])


if __name__ == "__main__":
    unittest.main()
