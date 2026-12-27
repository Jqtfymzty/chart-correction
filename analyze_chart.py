"""按镜像块复核正式测试指标，固定三组训练种子。

python -B analyze_chart.py --run runs/main --data data --out analysis

--out 使用新目录。必须提供完整测试输出和四个根清单。若已回收 dev 或
train 目录，同时核验相应文件。复算不会加载模型，也不会调用 GPU。
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import score

SEEDS = (42, 123, 2026)
BASE, MODES = ("frozen", "text_only"), ("sft", "larger", "xy")
FAMILIES = {m: [m] for m in BASE} | {m: [f"{m}_{s}" for s in SEEDS] for m in MODES}
NAMES = [name for names in FAMILIES.values() for name in names]
DOMAINS = ("id", "ood")
DIFF = {"xy_minus_sft": "sft", "xy_minus_larger": "larger"}
CONDITIONS = tuple(score.CONDITIONS)
BASE_METRICS = ("joint_accuracy", "numbers_accuracy", "comparison_accuracy")
METRICS = [("all", k) for k in (*BASE_METRICS, "group_accuracy", "edited_accuracy",
                               "unchanged_accuracy", "invalid_rate")]
METRICS += [(c, k) for c in CONDITIONS for k in BASE_METRICS]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=score._unique)


def vector(report):
    values = [report[k] for k in BASE_METRICS]
    values.extend([report["group_accuracy"], report["edited_fields"]["accuracy"],
                   report["unchanged_fields"]["accuracy"], report["invalid"] / report["n"]])
    values.extend(report["by_condition"][c][k] for c in CONDITIONS for k in BASE_METRICS)
    return np.array(values, dtype=float)


def verify_plan(plan):
    require(sorted(plan["seeds"]) == list(SEEDS) and sorted(plan["modes"]) == sorted(MODES),
            "种子或对照组与正式方案不符")
    require(plan["max_steps"] is None and plan["epochs"] == 2 and plan["js_weight"] == 1,
            "短训或非预设训练参数不能充当正式试验")


def check_predictions(rows, ids, name, fp):
    require(list(score._index(rows)) == ids, f"{name} 预测行数、ID 或顺序与请求不匹配")
    require(all(r["method"] == name and r["fingerprint"] == fp and isinstance(r["raw"], str)
                for r in rows), f"{name} 结果来源不一致")


def load(run, data):
    roots = {key: run / (key + ".json") for key in ("base", "plan", "dev_complete", "complete")}
    base, plan, dev, complete = (read(file) for file in roots.values())
    verify_plan(plan)
    require(sha(Path(score.__file__)) == base["code"]["score.py"], "评分脚本与 GPU 记录版本不同")
    require(dev["plan"] == sha(roots["plan"]) and plan["data"] == sha(data / "sha256.json"),
            "数据或训练计划与验证锁不匹配")
    for obj in (dev["models"], dev["dev"], complete):
        require(set(obj) == set(NAMES), "缺少正式模型或出现计划外模型")
    top, t = read(data / "sha256.json"), data / "test"
    for key in ("sources", "requests", "answers"):
        require(sha(t / (key + ".jsonl")) == top["test/" + key + ".jsonl"], key + " 校验失败")
    sources = score._read(t / "sources.jsonl")
    requests = score._index(score._read(t / "requests.jsonl"))
    gold = score._index(score._read(t / "answers.jsonl"))
    require(gold.keys() == requests.keys() and len(gold) == 800, "正式测试必须含 800 个匹配的请求")
    images = {s["group"]: s["image"] for s in sources}
    require(all(images[a["group"]] == requests[i]["image"] for i, a in gold.items()), "请求与图片不一致")
    file_hashes = {p.name: sha(p) for p in roots.values()}
    predictions = {}
    have_dev, have_train = (run / "dev").exists(), (run / "train").exists()
    for name in NAMES:
        sig = dev["models"][name]
        if name in BASE:
            require(sig is None, "冻结模型不应有适配器")
        else:
            require(isinstance(sig, list) and len(sig) == 3, "缺失适配器签名")
            if have_train:
                root = run / "train" / name
                files = ("summary.json", "adapter/adapter_model.safetensors", "adapter/adapter_config.json")
                require(sig == [sha(root / f) for f in files], name + " 适配器签名错误")
                cfg, summary = read(root / "config.json"), read(root / "summary.json")
                require(f"{cfg['mode']}_{cfg['seed']}" == f"{summary['mode']}_{summary['seed']}" == name
                        and cfg["pairs_sha256"] == top["train/pairs.jsonl"] and cfg["pairs"] == 1008
                        and summary["pairs_seen"] == 2016, name + " 训练记录与正式方案不符")
        if have_dev:
            require(dev["dev"][name] == sha(run / "dev" / (name + ".metrics.json")), name + " 验证指标校验失败")
        pred, metrics = run / "test" / (name + ".jsonl"), run / "test" / (name + ".metrics.json")
        key = [name, file_hashes["base.json"], top["test/requests.jsonl"], sig]
        fp = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        rows = score._read(pred)
        check_predictions(rows, list(requests), name, fp)
        require(sha(metrics) == complete[name] and score.evaluate(gold.values(), rows) == read(metrics),
                name + " 测试指标与原始输出复算不一致")
        predictions[name] = score._index(rows)
        file_hashes["test/" + pred.name] = sha(pred)
    provenance = dict(sha256=file_hashes, data_manifest=plan["data"], dev_files_verified=have_dev,
                      adapter_files_verified=have_train, score_sha256=base["code"]["score.py"])
    return gold, requests, sources, predictions, provenance


def blocks(gold, sources, expected=50):
    groups = score._groups(gold.values())
    require(len(sources) == len(groups) and {s["group"] for s in sources} == set(groups),
            "图片来源表重复或不完整")
    mirrors = defaultdict(list)
    for s in sources:
        mirrors[s["mirror"]].append(s)
    strata = {d: [] for d in DOMAINS}
    for mirror, ss in sorted(mirrors.items()):
        domain = ss[0]["domain"]
        require(len(ss) == 2 and domain in strata and ss[1]["domain"] == domain
                and ss[0]["query"] == ss[1]["query"], f"无效镜像块 {mirror}")
        ids = [groups[s["group"]][c]["id"] for s in sorted(ss, key=lambda s: s["group"]) for c in CONDITIONS]
        strata[domain].append((mirror, ids))
    require(all(len(v) == expected for v in strata.values()), "每域镜像块数不符合正式试验设计")
    return strata


def cube(gold, predictions, strata):
    # shape = 独立镜像块 × 11 次推理 × 各指标。每块 2 张图，8 题和固定字段分母。
    out = {}
    for domain in DOMAINS:
        rows = []
        for _, ids in strata[domain]:
            answers = [gold[i] for i in ids]
            rows.append([vector(score.evaluate(answers, [predictions[name][i] for i in ids])) for name in NAMES])
        out[domain] = np.array(rows)
    overall = np.concatenate(list(out.values())).mean(axis=0)
    for j, name in enumerate(NAMES):
        direct = vector(score.evaluate(gold.values(), predictions[name].values()))
        require(np.allclose(overall[j], direct, rtol=0, atol=1e-12), f"{name} 分块均值与全局复算不符")
    return out


def families(points):
    values = {family: points[:, [NAMES.index(n) for n in names], :] for family, names in FAMILIES.items()}
    for name, ref in DIFF.items():
        values[name] = values["xy"] - values[ref]  # 同种子、同镜像块内做差
    return values


def estimate(arrays, repeats=10000, seed=241213):
    """在各域内独立抽取有放回的成对镜像块，固定每个域的抽样个数和三组训练种子。"""
    rng = np.random.default_rng(seed)
    families_by_domain = {k: families(v) for k, v in arrays.items()}
    weights = {k: rng.multinomial(len(v), np.full(len(v), 1/len(v)), size=repeats)
               for k, v in arrays.items()}
    results = []
    for family in (*FAMILIES, *DIFF):
        for domain in ("all", *DOMAINS):
            domains = DOMAINS if domain == "all" else (domain,)
            parts = [families_by_domain[d][family] for d in domains]
            n = sum(map(len, parts))
            per_seed = np.concatenate(parts).mean(axis=0)
            mean = per_seed.mean(axis=0)
            sd = per_seed.std(axis=0, ddof=1) if len(per_seed) > 1 else None
            draws = sum(weights[d] @ part.mean(axis=1) for d, part in zip(domains, parts)) / n
            lo, hi = np.quantile(draws, [.025, .975], axis=0)
            for j, (condition, metric) in enumerate(METRICS):
                units = {"group_accuracy": 2, "edited_accuracy": 4, "unchanged_accuracy": 8}
                denom = units.get(metric, 8 if condition == "all" else 2) * n
                rows = dict(method=family, domain=domain, condition=condition, metric=metric,
                            n_mirrors=n, denominator_per_seed=denom, mean=float(mean[j]),
                            ci_low=float(lo[j]), ci_high=float(hi[j]),
                            seed_sample_sd=None if sd is None else float(sd[j]))
                for i, s in enumerate(SEEDS):
                    rows[f"seed_{s}"] = float(per_seed[i,j]) if sd is not None else None
                results.append(rows)
    return results


def examples(gold, requests, sources, predictions):
    """每个域、条件与结果类别按请求 ID 和预设种子顺序取一个代表。"""
    lookup = {s["group"]: s for s in sources}
    chosen = {}
    for rid in sorted(gold):
        a, q = gold[rid], requests[rid]
        s = lookup[a["group"]]
        truth = {k: a[k] for k in ("x", "y", "larger")}
        for seed in SEEDS:
            preds = {k: predictions[f"{k}_{seed}"][rid]["raw"] for k in MODES}
            correct = {k: score._parse(v) == truth for k, v in preds.items()}
            if correct["xy"] and correct["sft"]:
                continue
            label = ("修复" if correct["xy"] else "退步" if correct["sft"] else "共同失败")
            key = (s["domain"], a["condition"], label)
            chosen.setdefault(key, dict(domain=key[0], condition=key[1], outcome=label, seed=seed,
                                        id=rid, image=q["image"], mirror=s["mirror"], query=s["query"],
                                        source=s["data"], prompt=q["prompt"], truth=truth, predictions=preds))
    return [chosen[k] for k in sorted(chosen)]


def save(out, rows, cases, meta):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(metadata=meta, results=rows, cases=cases)
    (out / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                                       encoding="utf-8")
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["成对实例复核", "每个域、条件和结果类型取首个请求 ID，再按预设种子顺序选择。类别仅比较 xy 和 sft。"]
    if not cases:
        lines.append("两个方法均未出现三项全对指标上的错误。")
    for c in cases:
        lines.extend(["", f"{c['domain'].upper()} · {c['condition']} · {c['outcome']} · 种子 {c['seed']}",
                      f"题号 {c['id']}  图像 test/{c['image']}", c["prompt"],
                      "原图数据 "+json.dumps(c["source"], ensure_ascii=False),
                      "真值 "+json.dumps(c["truth"], ensure_ascii=False)])
        lines.extend(k+" "+json.dumps(v,ensure_ascii=False) for k,v in c["predictions"].items())
    (out / "cases.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "data", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=241213)
    a = p.parse_args()
    require(not a.out.exists() and a.bootstrap >= 1000, "输出目录须为新目录，抽样次数至少 1000")
    gold, requests, sources, preds, provenance = load(a.run, a.data)
    strata = blocks(gold, sources)
    rows = estimate(cube(gold, preds, strata), a.bootstrap, a.bootstrap_seed)
    cases = examples(gold, requests, sources, preds)
    meta = dict(provenance=provenance, training_seeds=SEEDS, bootstrap_seed=a.bootstrap_seed,
                draws=a.bootstrap, numpy=np.__version__, code_sha256=sha(Path(__file__)),
                method="同种子配对差异在块内取均值。按 ID、OOD 分层，镜像块有放回抽样，取 2.5% 和 97.5% 分位数。",
                interpretation="区间固定三个训练种子，仅刻画测试样本波动。训练波动另列样本标准差。所有值为比例，换算百分数或百分点乘 100。区间未作多重校正。",
                primary="all/all/joint_accuracy", comparison="xy_minus_sft",
                strata={k:[m for m,_ in v] for k,v in strata.items()})
    save(a.out, rows, cases, meta)
    for r in rows:
        if r["metric"] == "joint_accuracy" and r["condition"] == "all" and r["domain"] == "all":
            print(f"{r['method']:18} {r['mean']: .4f} [{r['ci_low']: .4f}, {r['ci_high']: .4f}]")


if __name__ == "__main__":
    main()
