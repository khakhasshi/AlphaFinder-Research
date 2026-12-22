# AlphaFinder Research

[![Checks](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml/badge.svg)](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml)
[研究引擎](https://github.com/khakhasshi/AlphaFinder) · [32 页论文](report/AlphaFinder_W1_W2.pdf) · [逐模型分析](study/evolution.zh-CN.md) · [480 条记录](study/tables/rounds.csv) · [数据字典](docs/data.md)

**大模型在 30 轮反馈后更会挖掘因子吗？** 8 个模型各做 30 轮趋势研究和 30 轮反转研究。每 10 轮新增的留出通过数从 **6 → 11 → 12**，但其中扣除单边 5 bp 后净年化为正的数量始终是 **2 → 2 → 2**。有些模型能修复失败的公式。增加轮次也增加了可供筛选的候选数。现有数据不足以把全部改善归因于反馈学习。

**An open archive of 480 adaptive factor proposals.** Eight model labels, two US equity tasks, 30 rounds each. Of 61 admitted signals, 29 passed the archived holdout screen and six of those remained positive under a 5 bp cost proxy. The [offline workflow](#reproduce) checks the public records and rebuilds the analysis without provider credentials or raw prices.

![每行对应一个模型在一个任务下的 30 次提交。灰色为淘汰，橙色为晋级后未通过，绿色为通过，蓝色为通过且成本后为正。](study/paths.svg)

每格代表一次提交，横向按轮次排列。W1 为动量与趋势，W2 为短期反转。下表的最后一列只统计 L3 通过者中扣费后净年化仍为正的因子。

| 归档标签 | 晋级 / 60 | W1 通过 | W2 通过 | 总通过 | 5 bp 后为正 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | 12 | 3 | 5 | 8 | 2 |
| GPT-6.2 Astra | 8 | 2 | 1 | 3 | 0 |
| GPT-6 Astra | 4 | 1 | 1 | 2 | 0 |
| Fable 5.2 | 11 | 2 | 1 | 3 | 2 |
| Fable 5.1 | 7 | 1 | 1 | 2 | 1 |
| Opus 5.5 | 8 | 1 | 4 | 5 | 0 |
| Kimi K3.1 | 10 | 6 | 0 | 6 | 1 |
| Haiku 5.5 | 1 | 0 | 0 | 0 | 0 |
| **合计** | **61** | **16** | **13** | **29** | **6** |

[模型汇总](data/models.csv) · [各轮新增产出](study/tables/segments.csv) · [父子修复](study/tables/pairs.csv) · [按验证集选一个](study/tables/choices.csv) · [成本敏感性](data/stress.csv)

## Reproduce

Use Python 3.11+ for the integrity check. For the complete analysis use uv with Python 3.14. After installing dependencies, the workflow runs locally without any network requests.

~~~sh
git clone https://github.com/khakhasshi/AlphaFinder-Research.git
cd AlphaFinder-Research
python3 verify.py
uv sync --locked --python 3.14
uv run --locked python verify.py --reproduce --sqlite
uv run --locked pytest -q
~~~

- **完整性检查**会核对 [公开文件哈希](SHA256SUMS)、16 条轨迹、模型与任务、逐条表达式、冻结方向、L3 判定和归档 L4 状态。
- **统计复算**会在 output/ 下重建并比较 30 张 CSV 和 45 个 TeX 图表。输入是脱敏逐轮记录、请求计量、历史 L3 逐日向量和样本统计。输出覆盖同名派生文件，包括可选的 output/merged_results.sqlite。它与原私人账本的字段范围不同。
- **论文编译与历史重放**见[复现指南](docs/reproduction.md)。仅在拥有匹配数据时才能从行情重新计算原指标。无需重新申请模型调用即可复核主要统计。

## 如何解读

1. L1 使用 2012–2018 年，L2 使用 2019–2021 年并参与筛选。L1 最后 6 个信号日有 9,244 条标签跨到 L2。原协议存在这一限制。
2. L3 为 2022-01-03 至 2024-06-28，共 620 个有效信号日。冻结方向后，以存档 Rank IC 大于 0.002 且毛年化大于 0 为通过条件。419 条未晋级记录没有 L3 观测。该批次没有解锁 L4。
3. 每个模型每项任务只有一条自适应轨迹。七个模型先做 10 轮再续跑 20 轮，Fable 5.2 的两组都用新的 30 轮完整替换。研究人员曾查看部分留出结果。模型名称沿用档案，历史表现不能推断其他服务版本的能力。
4. 共记录 611 次调用尝试，含 5 次失败。按归档费率估算约 41.04 美元。5 bp 为单边换手成本假设，未覆盖借券和真实冲击。结果用于研究，不能据此推断实盘表现。

## 仓库关系和授权

[AlphaFinder](https://github.com/khakhasshi/AlphaFinder) 负责当前引擎、回测与交互界面，可导入本仓库的 [61 条公式](data/admissions.csv)。本仓库独立保留[历史协议](protocol/src)、[论文源码](report)、[逐轮证据](records/runs)与[统计代码](scripts)，两边从 v0.1.0 开始配套发布。

代码使用 [MIT](LICENSE)。原创报告与公开数据汇编使用 [CC BY 4.0](DATA-LICENSE.md)。引用请附仓库、版本及修改说明，参见 [CITATION.cff](CITATION.cff)。不包含原始个股行情、账户凭据、请求或响应原文、私有账本。[贡献说明](CONTRIBUTING.md) · [安全说明](SECURITY.md)
