"""相邻两行是一对等价输入。监督答案按原位置标注，因果移位在这里完成。"""
import math

import torch
from torch.nn import functional as F


def paired_loss(logits, labels, field_ids, *, js_weight=0.0, mode="xy"):
    """返回 (总损失, SFT, JS)。logits 为 [2B,T,V]，其余张量为 [2B,T]。

    labels 用 -100 屏蔽提示与填充。field_ids 对 x、y、larger 的值分别
    标 1、2、3，其余标 0。SFT 按所有有效 token 平均，JS 分别在字段内、
    字段间、样本对间取均值。js_weight=0 时跳过 JS，返回零作占位。
    """
    if mode not in ("xy", "larger") or not math.isfinite(js_weight) or js_weight < 0:
        raise ValueError("mode 须为 xy 或 larger，js_weight 须为有限非负数")
    if logits.ndim != 3 or logits.shape[:2] != labels.shape or labels.shape != field_ids.shape:
        raise ValueError("logits、labels、field_ids 形状不匹配")
    batch, length, vocab = logits.shape
    if not batch or batch % 2 or length < 2 or vocab < 2:
        raise ValueError("需要完整配对，且序列长度和词表大小须至少为 2")
    if labels.dtype != torch.long or field_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("labels 须为 int64，field_ids 须为 int32 或 int64")
    if logits.device != labels.device or labels.device != field_ids.device:
        raise ValueError("所有张量须在同一设备上")

    valid = labels != -100
    bad = valid & ((labels < 0) | (labels >= vocab))
    bad |= (field_ids < 0) | (field_ids > 3) | (~valid & (field_ids != 0))
    if bad.any() or valid[:, 0].any() or not valid.any(1).all():
        raise ValueError("监督标签或字段越界、首位无前驱、空答案或屏蔽处标了字段")

    # 仅抽取预测答案所需的前一位置，避免将整段视觉提示的 logits 转成浮点 32 位。
    row, pos = valid.nonzero(as_tuple=True)
    targets = labels[row, pos]
    logp = F.log_softmax(logits[row, pos - 1], dim=-1, dtype=torch.float32)
    sft = F.nll_loss(logp, targets)
    if js_weight == 0:
        return sft, sft, sft.new_zeros(())

    # 以字段内序号对齐，允许两侧提示长度不同。截断、错配均显式报错。
    tags = field_ids[row, pos]
    components = []
    for key in ((1, 2) if mode == "xy" else (3,)):
        mask = field_ids == key
        counts = mask.sum(1)
        starts = mask[:, 1:] & ~mask[:, :-1]
        if not (starts.sum(1) == 1).all() or not torch.equal(counts[::2], counts[1::2]):
            raise ValueError(f"字段 {key} 缺失、不连续或配对长度不一致")
        left = (tags == key) & (row % 2 == 0)
        right = (tags == key) & (row % 2 == 1)
        if not torch.equal(targets[left], targets[right]):
            raise ValueError(f"字段 {key} 两侧目标 token 不一致")
        a, b = logp[left], logp[right]
        logm = torch.logaddexp(a, b) - math.log(2)
        js = 0.5 * ((a.exp() * (a - logm)).sum(-1) + (b.exp() * (b - logm)).sum(-1))
        # 每对每个字段权重相同，避免多 token 的数字支配损失。
        components.append((js.clamp_min(0) / counts[row[left]]).sum() / (batch // 2))
    consistency = torch.stack(components).mean()
    return sft + js_weight * consistency, sft, consistency
