"""按原图分组，严格评测图表勘误后的两个数值和比较结果。仅依赖标准库。"""

import argparse
import json
from pathlib import Path

CONDITIONS = ("original", "flip", "preserve", "irrelevant")


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("JSON 中有重复键")
    return obj


def _parse(raw):
    if isinstance(raw, str):
        try:
            p = json.loads(raw, object_pairs_hook=_unique)
        except (ValueError, RecursionError):
            return {}
        if (type(p) is dict and p.keys() == {"x", "y", "larger"}
                and type(p["x"]) is type(p["y"]) is int and p["larger"] in ("X", "Y")):
            return p
    return {}  # 结构错误时所有字段都判错，合法但数值错误则逐项计分。


def _index(rows):
    result = {}
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"无效或重复的 id: {key!r}")
        result[key] = row
    return result


def _groups(answers):
    groups = {}
    for a in answers:
        g, c = a.get("group"), a.get("condition")
        x, y = a.get("x"), a.get("y")
        if (not isinstance(g, str) or not g or c not in CONDITIONS
                or not all(type(i) is int and 10 <= i <= 99 for i in (x, y))
                or x == y or a.get("larger") != ("X" if x > y else "Y")
                or c in groups.setdefault(g, {})):
            raise ValueError(f"真值或条件错误: {a['id']}")
        groups[g][c] = a
    for g, rows in groups.items():
        if rows.keys() != set(CONDITIONS):
            raise ValueError(f"组 {g} 缺少条件")
        orig = rows["original"]
        for c, a in rows.items():
            diff = [k.upper() for k in ("x", "y") if a[k] != orig[k]]
            expected = {"original": "none", "irrelevant": "other"}.get(c)
            if (len(diff) != int(expected is None) or a.get("edited") != (expected or diff[0])
                    or (a["larger"] != orig["larger"]) != (c == "flip")):
                raise ValueError(f"组 {g} 的勘误与条件不符: {c}")
    return groups


def _mean(bits):
    return sum(bits) / len(bits) if bits else None


def _summary(rows):
    return {"n": len(rows), **{key + "_accuracy": _mean([r[key] for r in rows])
                               for key in ("joint", "numbers", "comparison")}}


def evaluate(answers, predictions):
    """概率均为 0–1，分母为零返回 None。漏答及格式不合规均计错。"""
    gold, pred = _index(answers), _index(predictions)
    if not gold or pred.keys() - gold.keys():
        raise ValueError("真值为空或包含未知预测 id")
    groups = _groups(gold.values())
    parsed = {i: _parse(p.get("raw")) for i, p in pred.items()}
    scores, changed, unchanged = {}, [], []
    for i, a in gold.items():
        p = parsed.get(i, {})
        values = {k: p.get(k) == a[k] for k in ("x", "y")}
        numbers, comp = all(values.values()), p.get("larger") == a["larger"]
        scores[i] = dict(numbers=numbers, comparison=comp, joint=numbers and comp)
        # 每组排除原图。flip/preserve 各改一个，irrelevant 两个查询值均不改。
        if a["condition"] != "original":
            for k, ok in values.items():
                (changed if k.upper() == a["edited"] else unchanged).append(ok)
    by_group = [{c: scores[a["id"]] for c, a in rows.items()} for rows in groups.values()]

    def breakdown(subset):
        return {"n_groups": len(subset),
                "group_accuracy": _mean([all(r["joint"] for r in g.values()) for g in subset]),
                "by_condition": {c: _summary([g[c] for g in subset]) for c in CONDITIONS}}

    return {**_summary(list(scores.values())), **breakdown(by_group),
            "missing": len(gold) - len(pred), "invalid": sum(not p for p in parsed.values()),
            "edited_fields": {"n": len(changed), "accuracy": _mean(changed)},
            "unchanged_fields": {"n": len(unchanged), "accuracy": _mean(unchanged)},
            "field_denominators": "仅三种勘误条件，每组 2 个改动字段、4 个未改字段，含漏答及无效输出",
            "original_numbers_correct": breakdown([g for g in by_group if g["original"]["numbers"]])}


def _read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line, object_pairs_hook=_unique) for line in f if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("answers", "predictions", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in (args.answers.resolve(), args.predictions.resolve()):
        parser.error("输出不得覆盖输入")
    report = evaluate(_read(args.answers), _read(args.predictions))
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
