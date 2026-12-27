"""单卡配对 LoRA 训练。仅读取本地 Qwen3-VL-2B-Instruct 权重和训练用 pairs.jsonl。

每个微批是一对等价的图文输入。--max-steps 限制优化器更新数，适用于先导检查。
模型接口按 transformers 4.57.6 的 modeling_qwen3_vl.py 编写。
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from time import perf_counter

from PIL import Image
import torch

if __package__:
    from .paired_loss import paired_loss
else:
    from paired_loss import paired_loss


TARGETS = r"model\.language_model\.layers\.\d+\.self_attn\.[qkvo]_proj"
ANSWER = re.compile(r'\{"x":([1-9][0-9]),"y":([1-9][0-9]),"larger":"([XY])"\}')


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("JSON 键重复")
    return result


def check_answer(text):
    match = ANSWER.fullmatch(text)
    if not match:
        raise ValueError("答案必须是按 x、y、larger 排序的紧凑 JSON，两数均为两位整数")
    x, y, who = match.groups()
    if x == y or who != ("X" if int(x) > int(y) else "Y"):
        raise ValueError("数值与比较结果不一致")
    return match


def read_pairs(path):
    root = path.parent.resolve()
    rows, seen = [], set()
    keys = {"id", "group", "image", "redrawn", "prompt", "new_prompt", "response"}
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=unique)
            if (not isinstance(row, dict) or not keys.issubset(row)
                    or not all(isinstance(row[k], str) and row[k].strip() for k in keys)
                    or row["id"] in seen):
                raise ValueError(f"第 {i} 行缺少有效字段或 id 重复")
            seen.add(row["id"])
            check_answer(row["response"])
            if any("<|" in row[k] for k in ("prompt", "new_prompt")):
                raise ValueError(f"第 {i} 行提示含特殊占位符")
            for k in ("image", "redrawn"):
                rel = Path(row[k])
                if rel.anchor or ".." in rel.parts or rel.suffix.lower() != ".png":
                    raise ValueError(f"第 {i} 行须使用本地相对 PNG 路径")
                image = (root / rel).resolve(strict=True)
                if not image.is_relative_to(root) or not image.is_file():
                    raise ValueError(f"第 {i} 行图片路径无效")
                row[k] = image
            if row["image"] == row["redrawn"]:
                raise ValueError(f"第 {i} 行原图和重绘图路径重复")
            for k in ('prompt', 'new_prompt'):
                row[k] += '直接输出单行紧凑的纯 JSON。第一个字符必须是 {，最后一个字符必须是 }。禁止 Markdown、代码块和反引号。'
            rows.append(row)
    if not rows:
        raise ValueError("训练集为空")
    return rows


def answer_tokens(tokenizer, text):
    """依据真实分词的字符偏移标值，避免把键名、提示里的数字或 EOS 算进 JS。"""
    match = check_answer(text)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text or len(ids) != len(offsets):
        raise ValueError("答案分词不能无损还原")
    tags, cursor = [], 0
    for start, end in offsets:
        if start != cursor or not start < end <= len(text):
            raise ValueError("答案分词偏移不连续")
        cursor = end
        hits = [j for j in (1, 2, 3) if start < match.end(j) and match.start(j) < end]
        if len(hits) > 1:
            raise ValueError("一个 token 跨越了多个字段")
        tags.append(hits[0] if hits else 0)
    if cursor != len(text) or not {1, 2, 3}.issubset(tags) or tokenizer.eos_token_id is None:
        raise ValueError("字段或结束符缺失")
    return ids + [tokenizer.eos_token_id], tags + [0]


def encode_pair(row, processor, config):
    """先用官方处理器展开图像占位，再追加统一答案。两侧左填充以对齐答案起点。"""
    prompts, images = [], []
    for pic, key in (("image", "prompt"), ("redrawn", "new_prompt")):
        with Image.open(row[pic], formats=["PNG"]) as im:
            images.append(im.convert("RGB"))
        user = [{"type": "image"}, {"type": "text", "text": row[key]}]
        prompts.append(processor.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True))
    batch = processor(text=prompts, images=images, padding=True, return_tensors="pt",
                      add_special_tokens=False)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    grid, pixels = batch["image_grid_thw"], batch["pixel_values"]
    if (ids.ndim != 2 or ids.shape[0] != 2 or mask.shape != ids.shape
            or not mask[:, -1].all() or (mask[:, 1:] < mask[:, :-1]).any()):
        raise ValueError("预期两条左填充的提示")
    merge = config.vision_config.spatial_merge_size
    if (grid.shape != (2, 3) or (grid <= 0).any() or (grid[:, 1:] % merge).any()
            or grid.prod(1).sum().item() != pixels.shape[0]):
        raise ValueError("图像块数量或网格尺寸不匹配")
    for seq, size in zip(ids, grid):
        n = size.prod().item() // (merge ** 2)
        loc = (seq == config.image_token_id).nonzero().flatten()
        if (len(loc) != n or loc[0] == 0 or loc[-1] + 1 >= len(seq)
                or loc[-1] - loc[0] + 1 != n
                or seq[loc[0] - 1] != config.vision_start_token_id
                or seq[loc[-1] + 1] != config.vision_end_token_id):
            raise ValueError("图像占位符数量、边界或顺序错误")

    answer, tags = answer_tokens(processor.tokenizer, row["response"])
    tail = torch.tensor([answer, answer], dtype=torch.long)
    inputs = dict(input_ids=torch.cat((ids, tail), dim=1),
                  attention_mask=torch.cat((mask, torch.ones_like(tail)), dim=1),
                  pixel_values=pixels, image_grid_thw=grid)
    # 仅让 LM head 为最后一个提示 token 及其后的答案投影词表。保留一格供因果移位。
    labels = torch.tensor([[-100] + answer] * 2, dtype=torch.long)
    fields = torch.tensor([[0] + tags] * 2, dtype=torch.long)
    return inputs, labels, fields


def load_model(folder, rank):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import peft
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    opts = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(str(folder), **opts)
    processor.tokenizer.padding_side = "left"
    if not processor.tokenizer.is_fast or processor.tokenizer.eos_token != "<|im_end|>":
        raise ValueError("需要 Qwen3-VL-Instruct 快速分词器及正确的结束符")
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(folder), dtype=torch.bfloat16, use_safetensors=True,
        attn_implementation="sdpa", **opts).to("cuda")
    base.requires_grad_(False)
    text = base.model.language_model
    targets = [n for n, _ in base.named_modules() if re.fullmatch(TARGETS, n)]
    if not targets or len(targets) != 4 * len(text.layers):
        raise RuntimeError("语言层注意力投影数量异常")
    text.config.use_cache = False
    text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = peft.LoraConfig(task_type="CAUSAL_LM", target_modules=TARGETS, r=rank,
                          lora_alpha=2 * rank, lora_dropout=0.0, bias="none")
    model = peft.get_peft_model(base, cfg, autocast_adapter_dtype=True)
    model.train()
    base.model.visual.eval()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if len(trainable) != 2 * len(targets) or any(
            not re.search(TARGETS + r"\.lora_[AB]\.default\.weight$", n)
            or p.dtype != torch.float32 for n, p in trainable):
        raise RuntimeError("可训练参数范围异常，预期语言层 LoRA A/B 的 FP32 权重")
    versions = dict(transformers=transformers.__version__, peft=peft.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name())
    return model, processor, base.config, versions


def train(model, processor, config, rows, args, device, stream):
    """在更新边界检查梯度和记录日志。尾批按实际配对数平均。"""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    weight = 0.0 if args.mode == "sft" else args.js_weight
    mode = "larger" if args.mode == "larger" else "xy"
    steps = seen = 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(rows), args.grad_accum):
            start_time = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            indices = order[start:start + args.grad_accum]
            sums = torch.zeros(3, device=device)
            for i in indices:
                inputs, labels, fields = encode_pair(rows[i], processor, config)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(**inputs, use_cache=False, return_dict=True,
                               logits_to_keep=labels.shape[1]).logits
                parts = paired_loss(logits, labels.to(device), fields.to(device),
                                    js_weight=weight, mode=mode)
                if not torch.isfinite(parts[0]):
                    raise FloatingPointError(f"损失非有限值，样本 {rows[i]['id']}")
                (parts[0] / len(indices)).backward()
                sums += torch.stack([v.detach() for v in parts])
                del inputs, logits, parts
            if any(p.grad is None for p in params):
                raise RuntimeError("LoRA 梯度断开，请检查梯度检查点与注入层")
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if steps == 0 and norm.item() == 0:
                raise RuntimeError("首次梯度全零")
            optimizer.step()
            steps += 1
            seen += len(indices)
            loss, sft, js = (sums / len(indices)).tolist()
            record = dict(step=steps, epoch=epoch, pair_ids=[rows[i]["id"] for i in indices],
                          loss=loss, sft=sft, js=js, grad_norm=norm.item(), lr=args.lr,
                          seconds=perf_counter() - start_time)
            if device.type == "cuda":
                record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            if steps == args.max_steps:
                return steps, seen
    return steps, seen


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["sft", "larger", "xy"], required=True)
    parser.add_argument("--js-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args(argv)
    if (min(args.epochs, args.rank, args.grad_accum) < 1
            or (args.max_steps is not None and args.max_steps < 1)
            or not 0 < args.lr < math.inf or not 0 <= args.js_weight < math.inf
            or (args.mode != "sft" and args.js_weight == 0)):
        parser.error("学习率、步数、轮数、秩、累积数及启用的 JS 权重须为正且有限")
    if not args.model_dir.is_dir() or not args.train_pairs.is_file():
        parser.error("模型目录或配对清单不存在")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out 必须为空目录或未创建的目录")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("真实训练需要支持 BF16 的 CUDA GPU")
    rows = read_pairs(args.train_pairs)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    model, processor, config, versions = load_model(args.model_dir.resolve(), args.rank)
    run = dict(vars(args), versions=versions, pairs=len(rows), targets=TARGETS,
               effective_js_weight=0.0 if args.mode == "sft" else args.js_weight,
               pairs_sha256=hashlib.sha256(args.train_pairs.read_bytes()).hexdigest(),
               trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "config.json").open("x", encoding="utf-8") as fp:
        json.dump(run, fp, default=str, indent=2)
    with (args.out / "train.jsonl").open("x", encoding="utf-8") as fp:
        steps, seen = train(model, processor, config, rows, args, torch.device("cuda"), fp)
    adapter = args.out / "adapter"
    model.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
    if not all((adapter / f).stat().st_size for f in ("adapter_model.safetensors", "adapter_config.json")):
        raise RuntimeError("导出的适配器不完整")
    summary = dict(steps=steps, pairs_seen=seen, mode=args.mode, seed=args.seed,
                   seconds=perf_counter() - began, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   adapter=adapter.name)
    with (args.out / "summary.json").open("x", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
