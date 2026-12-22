"""Fork completed trial state and resume the frozen research loop safely."""

import inspect
import json
from pathlib import Path
import shutil
import sqlite3
import textwrap
import types


def backup_database(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as src:
        with sqlite3.connect(target) as dst:
            src.backup(dst)


def fork_baseline(source, group, model, worker, target_rounds, allow_failed=False):
    baseline = json.loads((source / "result.json").read_text())
    valid_status = baseline["status"] == "completed" or (
        allow_failed and baseline["status"] == "failed"
    )
    if not valid_status or baseline["model"] != model or baseline["worker"] != worker:
        raise RuntimeError("Continuation baseline identity/status mismatch")
    n = len(baseline["trials"])
    if (not allow_failed and n != 10) or not 0 < n < target_rounds:
        raise RuntimeError(
            "Expected a completed ten-round baseline and a larger target"
        )
    if any(f.get("l4Unlocked") for f in baseline["admittedFactors"]):
        raise RuntimeError("Baseline has already opened L4")
    backup_database(source / "ledger.sqlite", group / "ledger.sqlite")
    if allow_failed:
        calls = sorted((source / "calls").glob("*.json"))
        last = json.loads(calls[-1].read_text())
        if not str(last.get("error", "")).startswith(
            "ConnectionClosedError:"
        ) or last.get("response"):
            raise RuntimeError(
                "Recovery only supports a closed connection with no response"
            )
        import re

        prompt = last["request"]["messages"][0]["content"][0]["text"]
        if not re.search(rf"第 {n + 1} 轮批量", prompt):
            raise RuntimeError("Failed request is not the next proposal round")
    archive = group / f"baseline{n}"
    archive.mkdir()
    shutil.copy2(source / "result.json", archive / "result.json")
    backup_database(source / "ledger.sqlite", archive / "ledger.sqlite")
    for history in source.glob("baseline*"):
        if history.is_dir():
            shutil.copytree(history, archive / history.name)
    if (source / "projects").exists():
        shutil.copytree(source / "projects", group / "projects")
    # The mining fork must not expose the already-observed holdout results.
    # Original reports remain verbatim in baseline10 and are reattached only
    # after the extended mining stage ends. No proposals are filtered by L3.
    with sqlite3.connect(group / "ledger.sqlite") as con:
        count = con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if count != len(baseline["trials"]):
            raise RuntimeError("Baseline database trial count mismatch")
        con.execute(
            "UPDATE admitted_factors SET l3_unlocked=0, l3_report_json=NULL, l4_unlocked=0, l4_report_json=NULL, l4_contaminated=0"
        )
        con.execute("DELETE FROM events WHERE worker_id='HUMAN_GATE_B'")
    if allow_failed:
        baseline["_retryRequest"] = last["request"]
        # Preserve original ten-round holdout reports without exposing them to
        # resumed mining; reattach after all 30 rounds, not through prompts.
        reports = {}
        for history in sorted(archive.glob("baseline*/result.json")):
            reports.update(json.loads(history.read_text()).get("l3Reports", {}))
        reports.update(baseline.get("l3Reports", {}))
        baseline["l3Reports"] = reports
    return baseline


def restore_runtime(engine, worker, target_rounds):
    trials = engine.ledger.list_worker_trials_chrono(worker, limit=250)
    state = engine.pod_states[worker]
    state.budget = target_rounds
    state.used_budget = len(trials)
    state.tried_expressions = {t["expression"] for t in trials}
    state.last_envelope = trials[-1]["diagnosisEnvelope"] if trials else None
    state.admitted_count = sum(t["status"] == "ADMITTED" for t in trials)
    state.consecutive_failures = 0
    for trial in reversed(trials):
        if trial["status"] == "ADMITTED":
            break
        state.consecutive_failures += 1
    state.status = "RUNNING"
    return trials


def resumed_loop_source(loop):
    source = textwrap.dedent(inspect.getsource(loop))
    before = "        round_idx = 0\n"
    if source.count(before) != 1:
        raise RuntimeError("Historical iteration initializer not found uniquely")
    source = source.replace(before, "        round_idx = st.used_budget\n")
    before = '        st.status = "DONE"\n'
    if source.count(before) != 1:
        raise RuntimeError("Historical loop completion not found uniquely")
    source = source.replace(
        before, "            self._benchmark_checkpoint()\n\n" + before
    )
    return source


def install_resumed_loop(engine, module, group, save):
    source = resumed_loop_source(module.MultiPodOrchestrator._run_single_pod)
    path = group / "resumed_loop.py"
    path.write_text(source)
    namespace = dict(module.__dict__)
    exec(compile(source, str(path), "exec"), namespace)
    engine._run_single_pod = types.MethodType(namespace["_run_single_pod"], engine)

    def checkpoint():
        trials = engine.ledger.list_trials(limit=250)
        n = len(trials)
        if n not in (20, 30):
            return
        directory = group / "checkpoints" / f"round{n}"
        directory.mkdir(parents=True, exist_ok=True)
        save(
            directory / "training.json",
            {
                "round": n,
                "trials": trials,
                "admittedFactors": engine.ledger.list_admitted_factors(),
                "usage": engine.ledger.get_llm_usage_summary(),
                "note": "Training state only; no new L3 evaluation at intermediate checkpoint.",
            },
        )
        backup_database(engine.ledger.db_path, directory / "ledger.sqlite")

    engine._benchmark_checkpoint = checkpoint
