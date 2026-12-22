# AlphaFinder Research

> **大语言模型的迭代搜索与因子的样本外表现——来自美股横截面 480 次提案的证据**
>
> [**下载中文 PDF**](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.2.0/AlphaFinder_W1_W2.pdf)（15 页）　·　[**Download English PDF**](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.2.0/AlphaFinder_W1_W2_EN.pdf) (16 pages)

[English](README.md) · **简体中文**　|　[下载数据集](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.1.0/AlphaFinder-Research-data-v0.1.0.zip) · [复算步骤](#复算步骤) · [研究引擎](https://github.com/khakhasshi/AlphaFinder/blob/main/README.zh-CN.md)

[![Checks](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml/badge.svg)](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml)
[代码 MIT](LICENSE) · [研究成果 CC BY 4.0](DATA-LICENSE.md)

**大模型经过 30 轮反馈，会更擅长挖掘美股因子吗？** 8 个模型各做 30 轮动量研究和 30 轮反转研究。每 10 轮新增通过留出检验的因子从 **6 个增至 11 个，再到 12 个**。其中按单边 5 个基点扣费后净年化仍为正的数量，**每段都是 2 个**。

Eight models, two equity tasks and 480 proposals. [Read the English results and reproduction guide](README.md).

![480 条提案中有 61 条晋级，29 条通过留出检验，6 条通过且扣费后净年化为正](docs/images/rounds.zh-CN.svg)

每段分母都是 160 次提案，重复和被拒绝的尝试也计入预算。原判检验信号强度和毛收益，成本测试进一步衡量换手的影响。[查看分段统计](study/tables/segments.csv) · [逐轮追踪全部提案](study/tables/rounds.csv)

## 不同模型擅长什么任务

![各模型在动量与反转任务中的通过数，以及 29 个通过项在不同成本假设下的留存数量](docs/images/tasks-costs.zh-CN.svg)

- **任务差异。** GPT-6.3 Astra 在两项任务中共通过 8 个。Kimi K3.1 的 6 个全部来自动量，Opus 5.5 的 5 个中有 4 个来自反转。
- **成本敏感性。** 单边成本从 3 个基点提高到 5 个基点，29 个通过项中净年化为正的数量从 19 个降到 6 个。成本为 10 个基点时，仅剩的两个来自同一条 Fable 5.2 趋势因子谱系。
- **迭代能力。** 部分公式经修改后有改善。每个模型在每项任务下只有一条自适应轨迹，难以把反馈作用与增加尝试、筛选和偶然性分开。实验过程中没有更新模型权重。

<details>
<summary>展开查看 8 个模型的详细计数与 16 条逐轮轨迹</summary>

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

![每行代表一个模型在一个任务下的 30 次提交。灰色为淘汰，橙色为晋级后未通过，绿色为通过，蓝色为通过且扣费后为正。](study/paths.svg)

每行从左至右是第 1 至 30 轮，W1 为动量与趋势，W2 为短期反转。末列在通过者中统计。[模型汇总](data/models.csv) · [父子修复](study/tables/pairs.csv) · [按验证集选一个](study/tables/choices.csv) · [成本敏感性](data/stress.csv)

</details>

[阅读全文《30 轮反馈能否提高因子挖掘能力？》](study/evolution.zh-CN.md)

## 实验架构

![提案环节使用训练和验证反馈，晋级后按冻结方向进行留出检验。公开记录和日度序列支持离线复算。](docs/images/architecture.zh-CN.svg)

| 阶段 | 样本范围 | 用途 |
| --- | --- | --- |
| L1 训练 | 2012–2018 | 筛查信号，冻结方向 |
| L2 验证 | 2019–2021 | 参与选择与后续提案 |
| L3 留出 | 2022-01-03 至 2024-06-28 | 评估晋级公式，共 620 个有效信号日 |
| L4 保留 | 2024-07-01 起 | 本批次未解锁 |

原判要求冻结方向后，存档秩相关系数（Rank IC）大于 0.002，且多空毛年化大于零。419 条未晋级记录没有 L3 观测。成本按换手估算，未计市场冲击与借券费用。

**解读边界。** L1 最后 6 个信号日有 9,244 条远期标签跨到 L2。七个模型在前 10 轮后续跑，两组 Fable 5.2 均由新跑的完整 30 轮替换。研究人员曾查看部分留出结果。模型名称沿用档案。共记录 [611 次调用尝试](data/requests.csv)，其中 5 次失败，按归档费率估算约 41.04 美元。

## 复算步骤

Python 3.11 及以上可用标准库校验公开档案。完整复算推荐使用 [uv](https://docs.astral.sh/uv/) 和 Python 3.14。安装依赖后可离线运行，无需行情订阅或模型密钥。

```sh
git clone https://github.com/khakhasshi/AlphaFinder-Research.git
cd AlphaFinder-Research
python3 verify.py
uv sync --locked --python 3.14
uv run --locked python verify.py --reproduce --sqlite
uv run --locked pytest -q
```

- **完整性检查**会核对 [公开文件哈希](SHA256SUMS)、16 条轨迹、模型与任务、逐条表达式、冻结方向、L3 判定和归档 L4 状态。
- **统计复算**会在 output/ 下重建并比较 30 张 CSV 和原研究归档的 45 个 TeX 图表，并核对[预印本图表输入](scripts/preprint.py)。输入是脱敏逐轮记录、请求计量、历史 L3 逐日向量和样本统计。输出覆盖同名派生文件，包括可选的 output/merged_results.sqlite。它与原私人账本的字段范围不同。
- **论文编译与历史重放**见[复现指南](docs/reproduction.md)。仅在拥有匹配数据时才能从行情重新计算原指标。无需重新申请模型调用即可复核主要统计。

运行 `python3 scripts/readme_figures.py` 可从已发布的 CSV 重新生成两种语言的结果图。[数据字典](docs/data.md)说明各表如何关联及字段单位。另见[晋级公式](data/admissions.csv)、[日度向量](data/replay)、[逐轮记录](records/runs)和[原始协议](protocol/src)。

## 把一条公式带进工作台

[A63-W1-13](data/replay/A63-W1-13.json) 在历史留出期内的 Rank IC 为 **0.00503**，多空毛年化 **+0.51%**，通过了 L3。但它的单边盈亏平衡成本只有 **1.17 个基点**。按 5 个基点计费，净年化降至 **−1.68%**。

按照[配套引擎的导入步骤](https://github.com/khakhasshi/AlphaFinder/blob/main/README.zh-CN.md#复用论文中的公式)，可以保留这条公式原先冻结的负方向。下图是导入后在**合成行情**上运行的诊断界面，上文数字来自历史档案。

![A63-W1-13 在引擎中的合成行情诊断，呈现分期 IC、分组净值和信号衰减](docs/images/diagnosis.png)

<details>
<summary>展开查看导入公式与依赖图</summary>

![A63-W1-13 应用冻结方向后的 DSL 表达式及编译检查](docs/images/imported.png)

</details>

## 仓库关系和授权

[AlphaFinder](https://github.com/khakhasshi/AlphaFinder) 负责当前引擎、回测与交互界面，可导入本仓库的 [61 条公式](data/admissions.csv)。本仓库独立保留[历史协议](protocol/src)、[预印本源码](report)、[逐轮证据](records/runs)与[统计代码](scripts)，两边从 v0.1.0 开始配套发布。

代码使用 [MIT](LICENSE)。原创报告与公开数据汇编使用 [CC BY 4.0](DATA-LICENSE.md)。引用请附仓库、版本及修改说明，参见 [CITATION.cff](CITATION.cff)。不包含原始个股行情、账户凭据、请求或响应原文、私有账本。[贡献说明](CONTRIBUTING.md) · [安全说明](SECURITY.md) 研究结果不能推断实盘表现。
