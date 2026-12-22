"""Continuation integrity: counters, immutable baseline and holdout isolation."""

import importlib.util
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "continuation", ROOT / "scripts/benchmark_continuation.py"
)
continuation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(continuation)


def test_fork_preserves_trials_memory_and_original_holdout(tmp_path):
    source = fixture(tmp_path, "global.openai.gpt-6.3-astra", "W2_REVERSAL", 10)
    group = tmp_path / "fork"
    baseline = continuation.fork_baseline(
        source, group, "global.openai.gpt-6.3-astra", "W2_REVERSAL", 30
    )
    assert baseline["l3Reports"]
    with sqlite3.connect(f"file:{source}/ledger.sqlite?mode=ro", uri=True) as original:
        with sqlite3.connect(group / "ledger.sqlite") as fork:
            for table in [
                "trials",
                "failure_graveyard",
                "pod_contrastive_memory",
                "pod_playbook_rules",
                "llm_usage_log",
            ]:
                assert (
                    original.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                    == fork.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                )
            assert fork.execute(
                "SELECT SUM(l3_unlocked), COUNT(l3_report_json) FROM admitted_factors"
            ).fetchone() == (0, 0)
            assert (
                original.execute(
                    "SELECT SUM(l3_unlocked) FROM admitted_factors"
                ).fetchone()[0]
                > 0
            )
    assert json.loads((group / "baseline10/result.json").read_text()) == baseline


def test_restore_runtime_uses_all_budgeted_trials_not_only_data_evaluations():
    trials = [
        {
            "status": "ADMITTED" if i == 4 else "REJECTED",
            "expression": str(i),
            "diagnosisEnvelope": {"i": i},
            "podTrialNo": max(0, i - 2),
        }
        for i in range(10)
    ]
    state = SimpleNamespace()
    engine = SimpleNamespace(
        pod_states={"W1": state},
        ledger=SimpleNamespace(list_worker_trials_chrono=lambda worker, limit: trials),
    )
    continuation.restore_runtime(engine, "W1", 30)
    assert state.used_budget == 10
    assert state.budget == 30
    assert state.consecutive_failures == 5
    assert state.admitted_count == 1
    assert state.last_envelope == {"i": 9}
    assert len(state.tried_expressions) == 10


def test_resume_adapter_changes_only_counter_and_checkpoint():
    path = ROOT / "protocol/src/alphafinder_research/orchestrator.py"
    import ast

    tree = ast.parse(path.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MultiPodOrchestrator"
    )
    node = next(
        n
        for n in cls.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_run_single_pod"
    )
    import textwrap

    source = (
        textwrap.dedent(
            "\n".join(path.read_text().splitlines()[node.lineno - 1 : node.end_lineno])
        )
        + "\n"
    )
    from unittest.mock import patch

    with patch.object(continuation.inspect, "getsource", return_value=source):
        resumed = continuation.resumed_loop_source(None)
    compile(resumed, "resumed_loop.py", "exec")
    reverted = resumed.replace(
        "        round_idx = st.used_budget\n", "        round_idx = 0\n"
    )
    reverted = reverted.replace("            self._benchmark_checkpoint()\n\n", "")
    assert reverted == source


def test_network_failure_fork_keeps_fourteen_rounds_and_old_holdouts(tmp_path):
    source = fixture(tmp_path, "global.moonshotai.kimi-k3.1", "W1_MOMENTUM", 14)
    group = tmp_path / "recovered"
    baseline = continuation.fork_baseline(
        source,
        group,
        "global.moonshotai.kimi-k3.1",
        "W1_MOMENTUM",
        30,
        allow_failed=True,
    )
    assert len(baseline["trials"]) == 14
    assert (
        "第 15 轮批量" in baseline["_retryRequest"]["messages"][0]["content"][0]["text"]
    )
    assert baseline["l3Reports"]["F-W1-007"]["status"] == "PASS"
    with sqlite3.connect(group / "ledger.sqlite") as con:
        assert con.execute("select count(*) from trials").fetchone()[0] == 14
        assert (
            con.execute(
                "select count(l3_report_json) from admitted_factors"
            ).fetchone()[0]
            == 0
        )


def fixture(tmp_path, model, worker, n):
    source = tmp_path / "source"
    source.mkdir()
    f = "F-W1-007"
    baseline = dict(
        status="failed" if n == 14 else "completed",
        model=model,
        worker=worker,
        trials=[{"trialId": i + 1} for i in range(n)],
        admittedFactors=[{"factorId": f}],
        l3Reports={f: {"status": "PASS"}},
    )
    (source / "result.json").write_text(json.dumps(baseline))
    with sqlite3.connect(source / "ledger.sqlite") as con:
        con.execute("CREATE TABLE trials(id INTEGER)")
        con.executemany("INSERT INTO trials VALUES(?)", [(i + 1,) for i in range(n)])
        for table in (
            "failure_graveyard",
            "pod_contrastive_memory",
            "pod_playbook_rules",
            "llm_usage_log",
        ):
            con.execute(f"CREATE TABLE {table} AS SELECT 1 AS test")
        con.execute("CREATE TABLE events AS SELECT 'HUMAN_GATE_B' AS worker_id")
        con.execute("""CREATE TABLE admitted_factors AS SELECT 1 AS l3_unlocked, 'ok' AS l3_report_json,
                       0 AS l4_unlocked, NULL AS l4_report_json, 0 AS l4_contaminated""")
    if n == 14:
        (source / "calls").mkdir()
        call = dict(
            error="ConnectionClosedError: test",
            request={"messages": [{"content": [{"text": "第 15 轮批量"}]}]},
        )
        (source / "calls/015.json").write_text(json.dumps(call))
        (source / "baseline10").mkdir()
        (source / "baseline10/result.json").write_text(
            json.dumps({"l3Reports": baseline["l3Reports"]})
        )
        baseline["l3Reports"] = {}
        (source / "result.json").write_text(json.dumps(baseline))
    return source
