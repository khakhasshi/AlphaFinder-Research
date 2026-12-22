# AlphaFinder Research

> **Iterative Search by Large Language Models and Out-of-Sample Factor Performance**
>
> [**Download English PDF**](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.2.0/AlphaFinder_W1_W2_EN.pdf) (16 pages)　·　[**下载中文 PDF**](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.2.0/AlphaFinder_W1_W2.pdf)（15 页）

**English** · [简体中文](README.zh-CN.md)　|　[Dataset ZIP](https://github.com/khakhasshi/AlphaFinder-Research/releases/download/v0.1.0/AlphaFinder-Research-data-v0.1.0.zip) · [Reproduce](#reproduce) · [Engine](https://github.com/khakhasshi/AlphaFinder)

[![Checks](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml/badge.svg)](https://github.com/khakhasshi/AlphaFinder-Research/actions/workflows/checks.yml)
[MIT code](LICENSE) · [CC BY 4.0 study](DATA-LICENSE.md)

**Do language models discover better equity factors after 30 rounds of feedback?** Eight models each proposed 30 momentum and 30 reversal signals. Later rounds produced more holdout passes. After a one-way cost of five basis points, just **two passes per ten-round block** stayed positive.

8 个模型、2 项任务、480 次提案。每 10 轮新增通过数从 6 个升到 12 个，其中扣费后仍为正的数量始终为 2 个。[查看完整中文解读](README.zh-CN.md)

![Of 480 proposals, 61 were admitted, 29 passed the holdout and six passed with positive net returns. New passes rose from six to eleven to twelve.](docs/images/rounds.svg)

Each block contains 160 attempts, including rejected and duplicate proposals. The 29 passes cleared a predictive and gross-return screen. Six of those passed the additional cost test. [Inspect the block counts](study/tables/segments.csv) or [trace every proposal](study/tables/rounds.csv).

## Which tasks suited each model?

![Holdout passes split by momentum and reversal, alongside the number of passes still positive at each cost assumption](docs/images/tasks-costs.svg)

- **Breadth.** GPT-6.3 Astra recorded eight passes across both tasks. Kimi K3.1 had six, all in momentum. Four of Opus 5.5’s five passes came from reversal.
- **Trading costs.** Raising the one-way cost assumption from 3 to 5 bp reduced the positive count among the 29 passes from 19 to six. At 10 bp the two remaining signals came from the same Fable 5.2 lineage.
- **Learning.** Individual revisions improved some proposals. One adaptive run per model and task cannot separate feedback effects from extra attempts, selection and chance. The experiment did not update model weights.

<details>
<summary>Compare all eight models and the 16 search paths</summary>

| Archive label | Admitted / 60 | W1 passes | W2 passes | All passes | Pass + positive at 5 bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra | 12 | 3 | 5 | 8 | 2 |
| GPT-6.2 Astra | 8 | 2 | 1 | 3 | 0 |
| GPT-6 Astra | 4 | 1 | 1 | 2 | 0 |
| Fable 5.2 | 11 | 2 | 1 | 3 | 2 |
| Fable 5.1 | 7 | 1 | 1 | 2 | 1 |
| Opus 5.5 | 8 | 1 | 4 | 5 | 0 |
| Kimi K3.1 | 10 | 6 | 0 | 6 | 1 |
| Haiku 5.5 | 1 | 0 | 0 | 0 | 0 |
| **Total** | **61** | **16** | **13** | **29** | **6** |

![One tile per proposal, ordered by round for each model and task](study/paths.svg)

W1 covers momentum and trend, W2 covers short-term reversal. Each row runs from round 1 to 30. [Model totals](data/models.csv) · [Lineage pairs](study/tables/pairs.csv) · [Selection by validation IC](study/tables/choices.csv) · [Cost grid](data/stress.csv) · [In-depth analysis in Chinese](study/evolution.zh-CN.md)

</details>

## Experiment design

![The 30-round feedback loop uses L1 and L2, then admitted formulas receive L3 evaluation. The archive supports offline statistical reproduction.](docs/images/architecture.svg)

| Stage | Dates | Role |
| --- | --- | --- |
| L1 · Training | 2012–2018 | Screen signals and fix the direction |
| L2 · Validation | 2019–2021 | Inform selection and subsequent proposals |
| L3 · Holdout | 2022-01-03 to 2024-06-28 | Score admitted formulas over 620 usable signal dates |
| L4 · Reserve | From 2024-07-01 | Remained locked for this cohort |

A pass requires archived rank information coefficient (Rank IC) above 0.002 and positive gross annualized spread in the frozen direction. The 419 rejected proposals have no L3 score. The cost model uses turnover as a proxy and excludes market impact and borrow fees.

**Limits on interpretation.** On the last six L1 signal days, 9,244 forward labels crossed into L2. Seven models resumed after ten rounds. Both Fable 5.2 paths were replaced with fresh 30-round runs. Researchers had seen some holdout results. Model names reflect archived identifiers. The [611 request attempts](data/requests.csv) include five failures and an estimated total cost of USD 41.04 at the archived rates.

## Reproduce

Python 3.11+ can verify the public archive with the standard library. For the full analysis, install [uv](https://docs.astral.sh/uv/) and use Python 3.14. Once dependencies are installed, statistical reproduction runs offline without raw prices or provider credentials.

```sh
git clone https://github.com/khakhasshi/AlphaFinder-Research.git
cd AlphaFinder-Research
python3 verify.py
uv sync --locked --python 3.14
uv run --locked python verify.py --reproduce --sqlite
uv run --locked pytest -q
```

| What you can check | Where to look |
| --- | --- |
| Identity, ancestry, formulas, directions and verdicts | [16 sanitized groups](records/runs) · [Manifest](records/manifest.json) · [Checksums](SHA256SUMS) |
| Daily IC, spreads, costs and validation choices | [L3 vectors](data/replay) · [Admitted formulas](data/admissions.csv) · [Data dictionary](docs/data.md) |
| 30 CSV tables, 45 archived exhibits and preprint inputs | [Analysis](scripts/analyse.py) · [Evolution analysis](evolution.py) · [Paper source](report) |
| Frozen evaluator and optional price-level replay | [Protocol](protocol/src) · [Reproduction guide](docs/reproduction.md) |

The [English paper](report/AlphaFinder_W1_W2_EN.pdf) and [Chinese edition](report/AlphaFinder_W1_W2.pdf) report paired intervals, cost sensitivity and all 61 holdout outcomes. Their shared [numerical inputs](scripts/preprint.py) are checked separately from the 45 archived exhibits. The command above replaces generated outputs in `output/`, including `merged_results.sqlite`, a database rebuilt from public tables. Regenerate the bilingual results figures with `python3 scripts/readme_figures.py`. Recalculating signals from prices requires a matching, licensed data snapshot.

## Follow one formula into the engine

[Trial A63-W1-13](data/replay/A63-W1-13.json) passed L3 with Rank IC **0.00503** and a gross annualized spread of **+0.51%**. Its break-even cost was only **1.17 bp** per side. The 5 bp estimate reduced its annualized spread to **−1.68%**.

The [companion engine](https://github.com/khakhasshi/AlphaFinder#try-an-archived-formula) imports this formula with its original negative direction. The screenshots show that workflow on **synthetic prices**. The numbers above come from the historical archive.

![Imported trial A63-W1-13 in the companion engine, with synthetic factor diagnostics and charts](docs/images/diagnosis.png)

<details>
<summary>See the imported formula and its dependency graph</summary>

![The compiler displays the expression for A63-W1-13 after applying its frozen direction](docs/images/imported.png)

</details>

## Use and citation

[MIT](LICENSE) covers code. [CC BY 4.0](DATA-LICENSE.md) covers original study materials and public compilations. Please cite the [release](CITATION.cff) and describe changes. Raw stock prices, provider transcripts, credentials and private ledgers are excluded. The historical results do not establish live trading performance.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Paired engine release](https://github.com/khakhasshi/AlphaFinder/releases/tag/v0.1.0)
