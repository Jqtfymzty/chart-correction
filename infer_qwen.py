"""Qwen3-VL-2B-Instruct 冻结推理。只接受本地权重和逐条独立的请求。

python -B infer_qwen.py --requests data/dev/requests.jsonl --dry-run
python -B infer_qwen.py --requests data/dev/requests.jsonl --model-dir MODEL --out preds.jsonl
参考 https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct#quickstart
"""
import argparse
import json
import os
from itertools import islice
from pathlib import Path
from time import perf_counter


def unique_keys(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("JSON 键重复")
    return row


def read_requests(path, limit, no_image):
    root = path.parent.resolve()
    seen, rows = set(), []
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(islice(stream, limit), 1):
            row = json.loads(line, object_pairs_hook=unique_keys)
            if (not isinstance(row, dict) or row.keys() != {"id", "image", "prompt"}
                    or not all(isinstance(v, str) and v.strip() for v in row.values())):
                raise ValueError(f"第 {n} 行只能包含非空字符串 id、image 和 prompt")
            if row["id"] in seen:
                raise ValueError(f"第 {n} 行 id 重复")
            seen.add(row["id"])
            rel = Path(row["image"])
            if rel.anchor or ".." in rel.parts or rel.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                raise ValueError(f"第 {n} 行需要本地相对图片路径")
            image = None
            if not no_image:
                from PIL import Image

                image = (root / rel).resolve(strict=True)
                if not image.is_relative_to(root):
                    raise ValueError(f"第 {n} 行图片超出请求目录")
                with Image.open(image, formats=["PNG", "JPEG"]) as im:
                    im.verify()
            rows.append((row["id"], image, row["prompt"]))
    if not rows:
        raise ValueError("请求文件为空")
    return rows


def load_local(folder):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    options = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(folder), **options)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(folder), dtype="auto", device_map="auto", use_safetensors=True, **options
    ).eval()
    model.requires_grad_(False)
    versions = {"torch": str(torch.__version__), "transformers": transformers.__version__}
    return model, processor, torch, versions


def predict(model, processor, image, prompt):
    content = []
    if image is not None:
        content.append({"type": "image", "image": str(image)})
    content.append({"type": "text", "text": prompt})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    prefix = len(inputs["input_ids"][0])
    # 本地 generation_config 默认采样，显式改成单束贪心。
    output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=128,
                            temperature=1.0, top_p=1.0, top_k=50)
    new_ids = output[0][prefix:]
    raw = processor.batch_decode(
        [new_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return {"raw": raw, "input_tokens": prefix, "output_tokens": len(new_ids)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-image", action="store_true", help="仅使用原提示词，不打开图片")
    parser.add_argument("--dry-run", action="store_true", help="只校验请求，不加载模型或写预测")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须是正整数")
    if not args.dry_run:
        if args.out is None or args.model_dir is None or not args.model_dir.is_dir():
            parser.error("推理需要 --out 和已存在的本地 --model-dir")
        if args.out.exists():
            parser.error("拒绝覆盖已有结果，请使用新的 --out 路径")
    rows = read_requests(args.requests, args.limit, args.no_image)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "requests": len(rows), "no_image": args.no_image}))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, processor, torch, versions = load_local(args.model_dir.resolve())
    config = dict(versions, model_dir=args.model_dir.name, no_image=args.no_image,
                  decoding="greedy", max_new_tokens=128)
    cuda = torch.cuda.is_available()
    with args.out.open("x", encoding="utf-8") as out, torch.inference_mode():
        for key, image, prompt in rows:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            result = predict(model, processor, image, prompt)
            if cuda:
                torch.cuda.synchronize()
            result.update(id=key, seconds=perf_counter() - start, config=config)
            if cuda:
                result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
    print(json.dumps({"predictions": len(rows), "out": str(args.out)}))


if __name__ == "__main__":
    main()
