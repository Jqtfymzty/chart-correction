"""独立的图表勘误数据。生成时只写入新目录，审计不需要访问先导集或模型。"""
import argparse
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from . import chart_render as base
    from .score import evaluate, _read
else:
    import chart_render as base
    from score import evaluate, _read

NAMES = ("Atlas Brook Cedar Dawn Elm Finch Gem Heath Isle June Knoll Luna Mars Nest Opal Pearl "
         "Quartz Reef Sage Tide Unity Vale West York Zest Bay Cloud Dune Echo Frost Gold Hope").split()
OOD_PROMPTS = [
    "核对报表时，请将 {x} 记为 X，将 {y} 记为 Y。{note}两者最后各有多少件？哪一方数量较大？",
    "按 X（{x}）、Y（{y}）的顺序列出核定后的件数，并指出数量较多者。{note}",
]
SIZES = {"train": {"id": 336}, "dev": {"id": 100}, "test": {"id": 100, "ood": 100}}
SEED = 673124
TABLES = ("requests", "answers", "pairs", "sources")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def draw_chart(path, data, style):
    """ID 使用柱外数字，OOD 换用深色柱内白字。两种方式都保留 1200×800 无损 PNG。"""
    if style.get("variant", "outside") == "outside":
        if isinstance(path, io.BytesIO):
            path.name = "chart.png"
        return base.draw_chart(path, data, style)
    im = Image.new("RGB", (1200, 800), "#F5F7FA")
    d = ImageDraw.Draw(im)
    bar = ["#1D4F70", "#356355", "#694781", "#963E4E"][style["palette"]]

    def label(x, y, value, size, bold=False, anchor="mm", ink="#1D293B"):
        d.text((x, y), str(value), font=base.font(size, bold), anchor=anchor, fill=ink)

    d.rectangle((0, 0, 1199, 104), fill="#E1E8F0")
    label(48, 50, "Project counts", 44, True, "lm")
    label(1152, 50, "Items", 30, False, "rm")
    horizontal = style["horizontal"]
    for tick in range(0, 101, 20):
        x, y = 192 + 8.7*tick, 690 - 5.04*tick
        line = (x, 135, x, 700) if horizontal else (128, y, 1148, y)
        d.line(line, fill="#CCD6E2", width=2)
        label(x if horizontal else 88, 740 if horizontal else y, tick, 26)
    for j, (name, v) in enumerate(data.items()):
        if horizontal:
            right, cy = 192 + 8.7*v, 194 + 112*j
            d.rectangle((192, cy-34, right, cy+34), fill=bar)
            label(166, cy, name, 30, anchor="rm")
            label(right-40, cy, v, 32, True, ink="white")
        else:
            cx, top = 230 + 204*j, 690 - 5.04*v
            d.rectangle((cx-62, top, cx+62, 690), fill=bar)
            label(cx, 740, name, 30)
            label(cx, top+25, v, 32, True, ink="white")
    im.save(path, format="PNG")


def prompt(query, edit, style):
    if style["variant"] == "outside":
        return base.make_prompt(query, edit, style["template"])
    note = ("无勘误，以图中数据为准。" if not edit else
            f"勘误：仅将 {edit[0]} 的件数更正为 {edit[1]}，其余均以图中数据为准。")
    return OOD_PROMPTS[style["template"]].format(x=query[0], y=query[1], note=note) + base.FORMAT


def query_schedule(rng):
    # 循环赛配对。每轮全部名称各出现一次，不重复无序查询对。
    names = rng.sample(NAMES, len(NAMES))
    for _ in range(len(names)-1):
        edges = list(zip(names[:16], names[::-1][:16]))
        rng.shuffle(edges)
        for edge in edges:
            yield rng.sample(edge, 2)
        names = [names[0], names[-1]] + names[1:-1]


def plan(seed=SEED):
    """只生成记录，不绘图。先分配镜像块，再生成四问和重绘，避免拆分镜像。"""
    rng = random.Random(seed)
    queries = query_schedule(rng)

    def uid():
        return f"{rng.getrandbits(96):024x}"

    def balanced(n):
        return rng.sample([0, 1] * (n//2), n)

    for split, domains in SIZES.items():
        rows = {name: [] for name in TABLES}
        for domain, size in domains.items():
            n = size // 2
            for side, horizontal, template, shared_flip in zip(*(balanced(n) for _ in range(4))):
                q, mirror = next(queries), uid()
                changed, fixed = q[side], q[1-side]
                names = q + rng.sample([k for k in NAMES if k not in q], 3)
                other = rng.choice(names[2:])
                rng.shuffle(names)
                style = dict(horizontal=bool(horizontal), palette=rng.randrange(4), template=template,
                             variant="inset" if domain == "ood" else "outside")
                middle, unrelated = rng.randint(22, 87), rng.randint(10, 99)
                for below in (True, False):
                    # 两图共享一次相关勘误，但未改字段分处更正值两侧，且原图的比较结论相反。
                    before_low = below == bool(shared_flip)
                    pivot = middle + (-1 if below else 1) * rng.randint(2, 5)
                    low = pivot - rng.randint(2, 6) if below else middle
                    high = middle if below else pivot + rng.randint(2, 6)
                    candidates = range(10, pivot) if before_low else range(pivot+1, 100)
                    old = rng.choice([v for v in candidates if v not in (low, high)])
                    pool = sorted(set(range(10, 100)) - {low, high, pivot, old, unrelated})
                    data = dict.fromkeys(names)
                    data[changed], data[fixed] = old, pivot
                    remaining = rng.sample(pool, 3)
                    for k in names:
                        if data[k] is None:
                            data[k] = remaining.pop()
                    group, image = uid(), f"images/{uid()}.png"
                    rows["sources"].append(dict(group=group, image=image, mirror=mirror, data=data,
                                                query=q, style=style, domain=domain))
                    edits = {"original": None, "flip": [changed, high if before_low else low],
                             "preserve": [changed, low if before_low else high], "irrelevant": [other, unrelated]}
                    for condition, edit in edits.items():
                        rid = uid()
                        edited = "none" if not edit else ("other" if edit[0] not in q else "XY"[side])
                        final = dict(data)
                        if edit:
                            final[edit[0]] = edit[1]
                        x, y = (final[k] for k in q)
                        answer = dict(x=x, y=y, larger="X" if x > y else "Y")
                        req = dict(id=rid, image=image, prompt=prompt(q, edit, style))
                        rows["requests"].append(req)
                        rows["answers"].append(dict(id=rid, group=group, condition=condition,
                                                    edit=edit, edited=edited, **answer))
                        if edit:
                            rows["pairs"].append(dict(**req, group=group, redrawn=f"redrawn/{uid()}.png",
                                                      new_prompt=prompt(q, None, style),
                                                      response=json.dumps(answer, separators=(",", ":"))))
        for group in rows.values():
            rng.shuffle(group)
        yield split, rows


def index(rows, key="id"):
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), "重复键 " + key)
    return result


def audit_rows(split, rows, unique):
    """独立从来源表复算真值，并构造每张 PNG 应对应的渲染参数。"""
    sources = index(rows["sources"], "group")
    requests, answers, pairs = (index(rows[k]) for k in TABLES[:3])
    require(Counter(s["domain"] for s in sources.values()) == SIZES[split], "域规模错误")
    require(requests.keys() == answers.keys() and {a["group"] for a in answers.values()} == sources.keys(),
            "来源或请求缺失")
    require(pairs.keys() == {i for i, a in answers.items() if a["edit"]}, "重绘对 ID 不一致")
    images, blocks, copy = {}, defaultdict(list), []
    texts, thresholds = defaultdict(list), defaultdict(list)

    def reserve(key):
        require(key not in unique, f"重复对象或跨集合泄漏 {key}")
        unique.add(key)

    def register(path, data, style, folder):
        require(Path(path).parent.as_posix() == folder and path.endswith(".png"), "图片路径错误")
        reserve(path)
        reserve(tuple(sorted(data.items())))
        images[path] = (data, style)

    for g, s in sources.items():
        reserve(g)
        style, data, q = s["style"], s["data"], s["query"]
        require(len(data) == len(set(data.values())) == 5 and set(data) <= set(NAMES)
                and len(q) == len(set(q)) == 2 and set(q) <= data.keys()
                and all(type(v) is int and 10 <= v <= 99 for v in data.values()), "原始表格错误")
        require(style["variant"] == ("inset" if s["domain"] == "ood" else "outside")
                and type(style["horizontal"]) is bool and style["palette"] in range(4)
                and style["template"] in (0, 1), "样式与域不符")
        register(s["image"], data, style, "images")
        blocks[s["mirror"]].append(s)
    for m, ss in blocks.items():
        reserve(m)
        reserve(tuple(sorted(ss[0]["query"])))
        require(len(ss) == 2 and all(ss[0][k] == ss[1][k] for k in ("query", "style", "domain"))
                and list(ss[0]["data"]) == list(ss[1]["data"]), "镜像块不成对")
    for i, a in answers.items():
        reserve(i)
        s, r, edit = sources[a["group"]], requests[i], a["edit"]
        q, style, data = s["query"], s["style"], dict(s["data"])

        def target():
            x, y = (data[k] for k in q)
            return dict(x=x, y=y, larger="X" if x > y else "Y")

        require(r == dict(id=i, image=s["image"], prompt=prompt(q, edit, style)), "提示与来源不一致")
        texts[s["mirror"], r["prompt"]].append(a)
        copy.append(dict(id=i, raw=json.dumps(target())))
        if edit:
            key, val = edit
            require(key in data and data[key] != val and type(val) is int and 10 <= val <= 99,
                    "非单字段更正")
            data[key] = val
            pair = pairs[i]
            register(pair["redrawn"], data, style, "redrawn")
            require(pair == dict(**r, group=a["group"], redrawn=pair["redrawn"],
                                 new_prompt=prompt(q, None, style),
                                 response=json.dumps(target(), separators=(",", ":"))), "配对目标不符")
            if key in q:
                thresholds[s["domain"]].append((val, target()["larger"] == "XY"[q.index(key)]))
        require(all(a[k] == v for k, v in target().items()), "真值不符")
    # 严格评分器同时核验原始/翻转/保留/无关条件及被修改的 X/Y 侧。
    demo = evaluate(rows["answers"], copy)
    require((demo["joint_accuracy"], demo["comparison_accuracy"], demo["group_accuracy"]) == (.5, .75, 0),
            "盲抄规则检查失败")
    shared = Counter()
    for (m, _), aa in texts.items():
        if len(aa) == 2:
            require({a["larger"] for a in aa} == {"X", "Y"}, "共享文字未产生反向比较")
            shared[m] += 1
    require(all(shared[m] == 3 for m in blocks), "共享文字数量错误")
    stats = {}
    for domain, count in SIZES[split].items():
        part = [s for s in sources.values() if s["domain"] == domain]
        require({k for s in part for k in s["query"]} == set(NAMES), "名称覆盖不足")
        require(sum(s["style"]["horizontal"] for s in part) == count//2, "方向失衡")
        active = thresholds[domain]
        best = max(sum(((v > t) == win) == direct for v, win in active)/len(active)
                   for t in range(9, 100) for direct in (False, True))
        require(best < .70, "勘误数值阈值捷径")
        stats[domain] = dict(groups=count, mirrors=count//2, shared_opposite_prompts=3*count//2,
                             active_edits=len(active), best_value_threshold_accuracy=best)
    return images, stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root/"sha256.json"}


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(data, indent=2, ensure_ascii=False), file=f)


def generate(root, seed=SEED):
    root.mkdir(parents=True, exist_ok=False)
    unique, report = set(), {}
    for split, rows in plan(seed):
        images, report[split] = audit_rows(split, rows, unique)
        folder = root/split
        for sub in ("images", "redrawn"):
            (folder/sub).mkdir(parents=True)
        for name, table in rows.items():
            base.write_jsonl(folder/(name+".jsonl"), table)
        with ThreadPoolExecutor(4) as executor:
            list(executor.map(lambda p: draw_chart(folder/p, *images[p]), images))
        write_json(folder/"settings.json", dict(seed=seed, split=split, groups=len(rows["sources"]),
                   independent_blocks=len(rows["sources"])//2, requests=len(rows["requests"]),
                   pairs=len(rows["pairs"]), domains=SIZES[split]))
        write_json(folder/"sha256.json", manifest(folder))
        print(split, report[split], flush=True)
    write_json(root/"audit_report.json", report)
    write_json(root/"sha256.json", manifest(root))


def audit(root, check_render=False):
    top = json.loads((root/"sha256.json").read_text(encoding="utf-8"))
    require(manifest(root) == top, "顶层文件清单不匹配")
    unique, report, seen = set(), {}, set()
    for split in SIZES:
        folder = root/split
        rows = {k: _read(folder/(k+".jsonl")) for k in TABLES}
        images, report[split] = audit_rows(split, rows, unique)
        hashes = json.loads((folder/"sha256.json").read_text(encoding="utf-8"))
        require(hashes == {p[len(split)+1:]: h for p, h in top.items()
                           if p.startswith(split+"/") and p != split+"/sha256.json"}, "子清单不匹配")
        require(set(images) == {p for p in hashes if p.endswith(".png")}, "图片集合不匹配")
        for name in images:
            require(hashes[name] not in seen, "图片内容重复")
            seen.add(hashes[name])
            with Image.open(folder/name) as im:
                require(im.size == (1200, 800) and im.format == "PNG" and im.mode == "RGB", name)
                im.verify()
        if check_render:
            # 只在原字体和渲染环境下逐张对比像素，跨环境使用默认 SHA256 核验。
            def check(name):
                buf = io.BytesIO()
                draw_chart(buf, *images[name])
                with Image.open(buf) as expected, Image.open(folder/name) as saved:
                    require(expected.tobytes() == saved.tobytes(), "像素不符 " + name)
            with ThreadPoolExecutor(4) as executor:
                list(executor.map(check, images))
    require(report == json.loads((root/"audit_report.json").read_text(encoding="utf-8")), "审计报告不符")
    return dict(splits=report, distinct_png=len(seen), pixel_check=check_render, manifest_sha256=sha(root/"sha256.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--audit", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--check-render", action="store_true")
    args = parser.parse_args()
    if args.out:
        generate(args.out, args.seed)
    print(json.dumps(audit(args.out or args.audit, args.check_render), indent=2))
