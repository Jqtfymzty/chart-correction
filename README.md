# Chart Correction

Can a vision-language model update one chart value from a written correction while preserving the others? This experiment compares three paired LoRA objectives on Qwen3-VL-2B.

![York 的读数从 26 改为 78，Vale 仍为 83，比较结论不变](assets/example.svg)

图中 York 有 26 件，Vale 有 83 件。勘误把 York 改成 78 件。如果只问「谁更多」，忽略勘误也能答对。因此每道题都要求模型同时报告两个数值和比较结果，**三个字段全对才得分**。

```json
{"x":78,"y":83,"larger":"Y"}
```

## 结果

测试集含 200 张合成底图，每图 4 问。微调组在同一批 800 题上分别运行 3 个训练种子，表中列出所有题次的准确率。

| 方法 | 约束位置 | 三字段全对 | 全对率 |
| --- | --- | ---: | ---: |
| 冻结模型，仅文本 | 无 | 4 / 800 | 0.50% |
| 冻结模型，图文输入 | 无 | 566 / 800 | 70.75% |
| 配对监督微调 `sft` | 无额外约束 | 2,392 / 2,400 | 99.67% |
| 结论一致性 `larger` | 比较结论 | 2,395 / 2,400 | 99.79% |
| 数值一致性 `xy` | 两项读数 | 2,398 / 2,400 | **99.92%** |

**多答对的 6 个题次来自哪里？** 与配对监督微调逐题对照，数值一致性组改对 7 个、改错 1 个。真正需要改写查询值时，两组都答对了 1,199 / 1,200 个题次。净增益出现在无需改写查询值的场景。

两个方法相差 **0.25 个百分点**。固定三个训练种子，按图表样式分层，对 100 个镜像块进行 10,000 次配对重采样，95% 区间为 [0.042, 0.500] 个百分点。仅 5 个块存在净差异。合成图直接标注整数，问题模板有限，尚不足以判断这项约束能否改善真实报表中的数值更新。

## 在 CPU 上复核

使用 Python 3.12，在仓库根目录运行。第一步只需 NumPy，无需权重或数据下载。

```bash
python -m pip install numpy==1.26.4
python summarize.py
```

[统计脚本](summarize.py) 读取[分块计数](results/block_counts.csv)。每行对应同一组的 2 张底图、8 道题。各模型列记录答对题数，`gained` 和 `lost` 记录三个种子合计的正反变化，`*_relevant` 只统计需要改写查询值的题次。复算用的是历史预测的汇总计数，重新推理需要下方的 GPU 环境。

安装其余依赖后可运行 29 项测试、重新生成图表并检查 800 条测试请求。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python formal_data.py --out data
python infer_qwen.py --requests data/test/requests.jsonl --dry-run
```

生成时使用新目录，脚本会自动检查 2,544 张 PNG，包含原图与重绘图。若已生成，可用 `python formal_data.py --audit data` 检查。字体差异会影响渲染，跨平台的图片与模型分数可能有变化。

## 实验设计

1. **构造反例。** [数据生成器](formal_data.py) 让两张图共享同一条勘误和提问，但让未修改的读数落在更正值两侧。由此得到必须看图才能判断的镜像题。镜像块整体划分到训练、验证或测试集，同一对查询对象不会跨集合复用。
2. **对齐两种输入。** 每张底图生成无勘误、结论翻转、结论不变、改动无关项四问。训练集 336 张底图的三类勘误构成 1,008 对样本，每对分别提供「原图加文字勘误」与「修正后的重绘图」，共用同一个目标答案。验证集有 100 张底图，测试集各有 100 张常规图和改变排版、提问模板的图。
3. **约束输出字段。** [训练脚本](train_qwen.py) 通过字符偏移标出数值和比较词元。[损失函数](paired_loss.py) 对齐同一字段内的目标词元，计算两路预测分布的 Jensen-Shannon 散度，再按字段和样本对取平均。三个方法共享监督损失，`larger` 和 `xy` 的额外损失权重均为 1。
4. **隔离评分。** 正式推理只读取请求与原图。每题单独构造上下文，不提供重绘图、配对信息或真值。[评分器](score.py) 对漏答、非法 JSON 和重复键计错，[统计脚本](analyze_chart.py) 验证清单并计算分层置信区间。

## 重新训练与评估

原实验使用单张 RTX 4090、CUDA 12.4、PyTorch 2.5.1、Transformers 4.57.6 和 PEFT 0.17.1。需要支持 BF16 的 CUDA 显卡。先在独立环境安装匹配驱动的 PyTorch 与 torchvision，再安装其余依赖。按 [Qwen3-VL-2B-Instruct 模型页](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 获取权重和处理器，放到 `weights/`。脚本只加载本地模型。

```bash
python -m pip install -r requirements-gpu.txt
python run_gpu.py --model-dir weights --data data --out runs/main --hours 12
python analyze_chart.py --run runs/main --data data --out analysis
```

[运行脚本](run_gpu.py) 会执行两种冻结基线和九次训练，再统一评估。正式实验使用种子 42、123、2026，各训练 2 轮。LoRA 仅作用于语言模型自注意力的 Q、K、V 和输出投影，秩为 8，缩放参数为 16，学习率为 0.0001。正式训练和批量推理对提示统一追加单行 JSON 格式要求。

`--hours` 是本地进程累计时间上限，按需调整。分析命令要求九次训练及全部评测已完成，输出到新目录。仓库仅包含代码、合成示例与分块计数，不包含模型权重和逐题推理日志。代码整理与实验脚本编写使用了 AI 辅助。
