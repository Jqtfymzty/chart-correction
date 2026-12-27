"""在仓库根目录运行 python -m unittest discover -s tests，仅用临时合成图片和模拟对象。"""
import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import infer_qwen as cli


class Inputs(dict):
    def to(self, device):
        return self


class InferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.requests = self.root / "requests.jsonl"
        self.output = self.root / "preds.jsonl"
        self.image = self.root / "images" / "demo.png"
        self.image.parent.mkdir()
        Image.new("RGB", (24, 24), "white").save(self.image)
        self.first = {"id": "u1", "prompt": "问题一", "image": "images/demo.png"}
        self.second = dict(self.first, id="u2", prompt="问题二")
        self.write(self.first, self.second)
        self.args = ["--requests", str(self.requests)]
        self.run_args = self.args + ["--model-dir", str(self.root), "--out", str(self.output)]

    def write(self, *rows):
        self.requests.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_dry_run_no_model_no_output(self):
        with patch.object(cli, "load_local") as load, redirect_stdout(io.StringIO()) as log:
            cli.main(self.args + ["--dry-run", "--limit", "1", "--out", str(self.output)])
        load.assert_not_called()
        self.assertEqual(json.loads(log.getvalue())["requests"], 1)
        self.assertFalse(self.output.exists())

    def test_invalid_requests(self):
        for invalid in (self.first, dict(self.second, extra="bad"), dict(self.second, prompt=" "),
                        dict(self.second, image="../outside.png"), dict(self.second, image="/x.png")):
            self.write(self.first, invalid)
            with self.assertRaises(ValueError):
                cli.main(self.args + ["--dry-run"])
        self.image.write_bytes(b"bad")
        with self.assertRaises(OSError):
            cli.main(self.args + ["--dry-run"])

    def test_output_conflict(self):
        self.output.write_text("do not overwrite", encoding="utf-8")
        with patch.object(cli, "load_local") as load, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(self.run_args + ["--no-image"])
        load.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "do not overwrite")

    def test_one_context_per_request(self):
        for text_only in (False, True):
            with self.subTest(text_only=text_only):
                if text_only:
                    self.image.unlink()
                    self.output.unlink()
                model, processor, torch = MagicMock(), MagicMock(), MagicMock()
                torch.inference_mode.return_value = nullcontext()
                torch.cuda.is_available.return_value = False
                processor.apply_chat_template.return_value = Inputs(input_ids=[[1, 2, 3]])
                model.generate.return_value = [[1, 2, 3, 77, 88]]
                processor.batch_decode.return_value = ["  raw\n"]
                mocks = (model, processor, torch, {})
                with patch.object(cli, "load_local", return_value=mocks), redirect_stdout(io.StringIO()):
                    cli.main(self.run_args + (["--no-image"] if text_only else []))
                rows = [json.loads(s) for s in self.output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([r["id"] for r in rows], ["u1", "u2"])
                for i, source in enumerate((self.first, self.second)):
                    messages = processor.apply_chat_template.call_args_list[i].args[0]
                    content = [] if text_only else [{"type": "image", "image": str(self.image.resolve())}]
                    content.append({"type": "text", "text": source["prompt"]})
                    self.assertEqual(messages, [{"role": "user", "content": content}])
                    self.assertFalse(model.generate.call_args_list[i].kwargs["do_sample"])
                    self.assertEqual(model.generate.call_args_list[i].kwargs["num_beams"], 1)
                    self.assertEqual(processor.batch_decode.call_args_list[i].args[0], [[77, 88]])
                    self.assertEqual(rows[i]["raw"], "  raw\n")
                    self.assertEqual(rows[i]["config"]["no_image"], text_only)
                    self.assertGreaterEqual(rows[i]["seconds"], 0)


if __name__ == "__main__":
    unittest.main()
