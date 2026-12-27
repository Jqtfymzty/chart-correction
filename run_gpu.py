"""Train and evaluate the paired models locally on one GPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import infer_qwen, score
else:
    import infer_qwen, score

HERE = Path(__file__).resolve().parent
MODES = ("sft", "larger", "xy")
BASE = ("frozen", "text_only")


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=infer_qwen.unique_keys)


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"配置或文件发生变化，请新建 RUN 目录：{path}")
    else:
        save(path, value)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


class Budget:
    """Only one child (training or inference) runs at a time. Persist elapsed time on each poll."""
    def __init__(self, root, hours):
        self.root = root
        self.clock = root / "clock.json"
        self.previous = read(self.clock)["elapsed_seconds"] if self.clock.exists() else 0
        self.start, self.total = time.monotonic(), hours * 3600

    def tick(self):
        used = self.previous + time.monotonic() - self.start
        save(self.clock, {"elapsed_seconds": used, "limit_seconds": self.total})
        return self.total - used - 10  # leave time to stop the child and close logs

    def command(self, label, *parts):
        cmd = [sys.executable, "-B", "-u", *map(str, parts)]
        if self.tick() <= 0:
            raise TimeoutError(label)
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as events, (
                self.root / f"{label}.log").open("ab") as log:
            print(json.dumps(dict(time=time.time(), start=label, command=cmd)), file=events, flush=True)
            print("Running", label, flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as proc:
                try:
                    while proc.poll() is None:
                        left = self.tick()
                        if left <= 0:
                            raise TimeoutError(label)
                        try:
                            proc.wait(timeout=min(5, left))
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    print(json.dumps(dict(time=time.time(), end=label, code=proc.returncode)),
                          file=events, flush=True)
                    self.tick()
            if proc.returncode:
                raise RuntimeError(f"{label} 失败，请检查 {log.name}")


def generate_batch(model, processor, rows):
    # 每个 batch 元素只有一条用户消息。左填充后按统一输入宽度剔除前缀。
    chats = []
    for _, image, prompt in rows:
        content = [] if image is None else [{"type": "image", "image": str(image)}]
        content.append({"type": "text", "text": prompt + '直接输出单行紧凑的纯 JSON。第一个字符必须是 {，最后一个字符必须是 }。禁止 Markdown、代码块和反引号。'})
        chats.append([{"role": "user", "content": content}])
    processor.tokenizer.padding_side = "left"
    inputs = processor.apply_chat_template(chats, tokenize=True, add_generation_prompt=True,
                                           padding=True, return_dict=True, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=128,
                            temperature=1.0, top_p=1.0, top_k=50, use_cache=True)
    tail = output[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    lengths = inputs["attention_mask"].sum(-1).tolist()
    generated = (tail != processor.tokenizer.pad_token_id).sum(-1).tolist()
    return [dict(id=row[0], raw=raw, input_tokens=n, output_tokens=m)
            for row, raw, n, m in zip(rows, decoded, lengths, generated, strict=True)]


def predict_worker(requests, output, model_dir, adapter, size, limit, method, fingerprint):
    """This subprocess receives requests, never paired examples, group metadata, or answers."""
    rows = infer_qwen.read_requests(Path(requests), int(limit) or None, method == "text_only")
    if any(img and img.parent != Path(requests).resolve().parent / "images" for _, img, _ in rows):
        raise ValueError("评测只接受 images 下的独立原图")
    path, batch = Path(output), int(size)
    count = completed(path, [r[0] for r in rows], fingerprint)
    if count == len(rows):
        return
    model, processor, torch, versions = infer_qwen.load_local(Path(model_dir))
    if not torch.cuda.is_available() or any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("需要完整载入 CUDA 的本地模型，请检查 GPU 或可用显存")
    if adapter:
        import peft
        model = peft.PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True).eval()
        versions["peft"] = peft.__version__
    print(dict(versions, device=torch.cuda.get_device_name(), method=method, resume=count))
    with torch.inference_mode(), path.open("a", encoding="utf-8") as f:
        for start in range(count, len(rows), batch):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            predictions = generate_batch(model, processor, rows[start:start + batch])
            torch.cuda.synchronize()
            duration = time.perf_counter() - t0
            for result in predictions:
                result.update(method=method, fingerprint=fingerprint, seconds=duration / len(predictions),
                              batch_size=len(predictions), peak_allocated_bytes=torch.cuda.max_memory_allocated())
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions))
            f.flush()
            print(f"{start + len(predictions)}/{len(rows)} {duration:.3f}s")


def completed(path, ids, fingerprint):
    if not path.exists():
        return 0
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):  # preserve an interrupted final write for inspection
        path.rename(path.with_suffix(f".interrupted-{time.time_ns()}"))
        path.write_bytes(raw[:raw.rfind(b"\n") + 1])
    rows = score._read(path)
    if ([p["id"] for p in rows] != ids[:len(rows)]
            or any(p["fingerprint"] != fingerprint or not isinstance(p["raw"], str) for p in rows)):
        raise ValueError(f"已有预测与请求或模型不匹配：{path}")
    return len(rows)


def adapter_signature(folder):
    files = ["summary.json", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"]
    if all((folder / key).is_file() and (folder / key).stat().st_size for key in files):
        if isinstance(read(folder / files[0]), dict) and isinstance(read(folder / files[2]), dict):
            return [digest(folder / key) for key in files]
    return None


def fit(a, budget, mode, seed):
    name = f"{mode}_{seed}"
    folder = a.out / "train" / name
    folder.parent.mkdir(exist_ok=True)
    if folder.exists() and not adapter_signature(folder):
        # No optimizer checkpoint is exported; keep the interrupted run and restart this seed only.
        folder.rename(folder.with_name(f"{name}.incomplete-{time.time_ns()}"))
    if not folder.exists():
        steps = [] if a.max_steps is None else ["--max-steps", a.max_steps]
        budget.command(f"train_{name}", HERE / "train_qwen.py", "--model-dir", a.model_dir,
                       "--train-pairs", a.data / "train/pairs.jsonl", "--out", folder,
                       "--mode", mode, "--js-weight", 1, "--epochs", a.epochs, "--seed", seed, *steps)
    if not adapter_signature(folder):
        raise ValueError(f"未找到完整的训练结果：{folder}")


def assess(a, budget, split, method, signature=None):
    data = a.data / split
    folder = a.out / split
    folder.mkdir(exist_ok=True)
    predictions = folder / f"{method}.jsonl"
    requests = data / "requests.jsonl"
    ids = list(score._index(score._read(requests)))
    if not ids:
        raise ValueError(f"无评测请求：{requests}")
    key = [method, digest(a.out / "base.json"), digest(requests), signature]
    fingerprint = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    count = completed(predictions, ids, fingerprint)
    target = len(ids)
    if count < target:
        adapter = "" if method in BASE else a.out / "train" / method / "adapter"
        budget.command(f"{split}_{method}", HERE / "run_gpu.py", "_predict", requests, predictions,
                       a.model_dir, adapter, a.batch_size, target, method, fingerprint)
        count = completed(predictions, ids, fingerprint)
        if count != target:
            raise ValueError(f"预测行数不符：{predictions}")
    if count == len(ids):
        answers = score._read(data / "answers.jsonl")
        if score._index(answers).keys() != set(ids):
            raise ValueError(f"请求与真值 ID 不对应：{data}")
        metrics = score.evaluate(answers, score._read(predictions))
        seal(folder / f"{method}.metrics.json", metrics)
        print(split, method, "joint_accuracy", metrics["joint_accuracy"], flush=True)


def workflow(a, budget):
    # Verify local model identity once per invocation, including weights and chat formatting.
    files = sorted(p for p in a.model_dir.iterdir() if p.suffix in {".json", ".safetensors", ".jinja", ".txt"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("--model-dir 应为本地 Qwen3-VL-2B-Instruct safetensors 目录")
    hashes = {}
    for p in files:
        if budget.tick() <= 0:
            raise TimeoutError("model verification")
        hashes[p.name] = digest(p)
    seal(a.out / "base.json", dict(model=hashes, batch_size=a.batch_size, max_new_tokens=128,
                                  code={p.name: digest(p) for p in [Path(__file__), HERE / "infer_qwen.py",
                                                                    HERE / "score.py"]}))
    plan = dict(data=digest(a.data / "sha256.json"), seeds=a.seeds, modes=list(MODES),
                epochs=a.epochs, max_steps=a.max_steps, js_weight=1,
                training={name: digest(HERE / name) for name in ("paired_loss.py", "train_qwen.py")})
    seal(a.out / "plan.json", plan)
    budget.command("data_audit", HERE / "formal_data.py", "--audit", a.data)
    grid = [(mode, seed) for seed in a.seeds for mode in MODES]
    if a.stage in ("train", "all"):
        for name in BASE:
            assess(a, budget, "dev", name)
        for mode, seed in grid:
            fit(a, budget, mode, seed)
            name = f"{mode}_{seed}"
            assess(a, budget, "dev", name, adapter_signature(a.out / "train" / name))
    locked = a.out / "dev_complete.json"
    if a.stage == "test" and not locked.exists():
        raise ValueError("独立测试前必须跑完所有训练和验证")
    models = {k: None for k in BASE}
    for mode, seed in grid:
        name = f"{mode}_{seed}"
        models[name] = adapter_signature(a.out / "train" / name)
        if not models[name]:
            raise ValueError(f"模型不完整：{name}")
    dev = {k: digest(a.out / "dev" / f"{k}.metrics.json") for k in models}
    seal(locked, dict(models=models, dev=dev, plan=digest(a.out / "plan.json")))
    if a.stage != "train":
        for name, signature in models.items():
            assess(a, budget, "test", name, signature)
        seal(a.out / "complete.json", {k: digest(a.out / "test" / f"{k}.metrics.json") for k in models})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hours", required=True, type=float)
    parser.add_argument("--stage", choices=("train", "test", "all"), default="all")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int)
    a = parser.parse_args(argv)
    if (not math.isfinite(a.hours) or a.hours <= 0 or min(a.seeds) < 0
            or len(a.seeds) != len(set(a.seeds))
            or any(x is not None and x <= 0 for x in (a.epochs, a.batch_size, a.max_steps))):
        parser.error("时限和步数须为正，种子须非负且不重复")
    if not a.model_dir.is_dir():
        parser.error("找不到本地权重目录")
    a.model_dir = a.model_dir.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()) and not (a.out / "clock.json").exists():
        parser.error("指定目录已非空且没有本实验运行记录")
    with (a.out / ".lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = Budget(a.out, a.hours)
        try:
            workflow(a, budget)
        except TimeoutError as e:
            print(f"累计时限到，已停止本脚本的任务 {e}。", file=sys.stderr)
            return 124
        finally:
            budget.tick()
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_predict"]:
        predict_worker(*sys.argv[2:])
    else:
        sys.exit(main())
