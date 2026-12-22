# 数据字典与关联键

以 **A63-W1-13** 为例。A63 是 [模型代码](../data/models.csv)，W1 是任务，13 是从 1 开始的提交序号。每个 key 全局唯一。factorId 和 parentTrialId 都局限于同一模型和任务，不可跨组单独连接。相同表达式或方向哈希仍可对应多个提交。

| 位置 | 一行或一个文件的含义 |
| --- | --- |
| [manifest](../records/manifest.json) | 模型标识、归档费率、任务、数据摘要、Fable 5.2 替换规则、原始结果指纹 |
| [示例组](../records/runs/gpt6.3-astra/W1_MOMENTUM/result.json) | 每组 30 条候选、母项、假设与表达式、拒绝原因、冻结方向、留出报告。superseded 仅供旧组对照 |
| [trials](../data/trials.csv) | 480 次提交。stageReached 是止步阶段，rejectCode 是拒绝原因，astHash 和 dirHash 标记表达式与忽略方向的哈希 |
| [admissions](../data/admissions.csv) | 61 条晋级公式。原式与 direction 同时使用。l3Status 是存档判定，ic 和 grossAnn 取重放精度。net5 为成本后年化，be 为单边盈亏平衡基点。both5 要求 L1 净夏普和 L3 净年化都为正，与本页 README 最后一列口径不同 |
| [requests](../data/requests.csv) | 以 code、worker、seq 联合定位一次请求。proposal、reflection、repair 分别表示提案、反思、修复。nonSuccess 包括未成功尝试。ms 为毫秒，costUSD 为估算美元 |
| [workers](../data/workers.csv)、[models](../data/models.csv) | 16 个任务与 8 个模型汇总。calls 来自请求计量，recorded 是运行器记账次数 |
| [replay](../data/replay) | calendar.json 含 625 个交易日。每条晋级记录按日期保存 IC、价差与重放摘要。有效信号止于 2024-06-21 |
| [IC](../data/l3_ic_by_signal_date.csv)、[价差](../data/l3_spreads_by_signal_date.csv) | 按信号日对齐的横截面统计。五期收益重叠，不可逐日连续复利 |
| [组合](../data/portfolio_nav.csv)、[起点](../data/rebalance_phases.csv) | 非重叠持有路径与不同调仓起点结果 |
| [逐轮分析](../study/tables/rounds.csv) | 合并后的提交、假设、分支、父项状态、结果与费用，含所有失败提案 |
| [选择](../study/tables/choices.csv)、[次序对照](../study/tables/order_control.csv) | 按验证期 IC 在给定预算内选取，L3 用于事后比较 |

收益和 IC 为小数。单边 5 bp = 0.0005。按五期多空价差，净年化 = (平均毛价差 − 2 × 平均换手 × 0.0005) × 252 / 5。空白的未观测指标应保留缺失。未晋级项仅在按提交计算命中率时记作未命中。

## SQLite 示例

执行复算后运行以下查询。每条候选有零条或一条晋级记录。合并调用表前请按模型、任务和轮次聚合，以免重复计算。

~~~sql
SELECT t.code, t.worker, count(*) AS attempts, count(a.key) AS admitted,
       sum(t.passed) AS passed,
       sum(CASE WHEN t.passed = 1 AND a.net5 > 0 THEN 1 ELSE 0 END) AS positive
FROM trials AS t LEFT JOIN admissions AS a ON t.key = a.key
GROUP BY t.code, t.worker ORDER BY t.code, t.worker;
~~~
