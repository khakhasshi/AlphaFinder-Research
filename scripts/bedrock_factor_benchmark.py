"""Isolated, resumable W1/W2 benchmark using the recovered November engine.

AWS authentication is resolved by boto3 from the selected AWS profile.
No credentials are exported. Model requests/responses and SDK token usage are
archived, including calls the legacy parser retries. Completed groups are never
rerun automatically; partial groups require a new campaign directory to rerun.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gpt6.3-astra": ("global.openai.gpt-6.3-astra", 8, 40, 0.4, 10),
    "gpt6.2-astra": ("global.openai.gpt-6.2-astra", 8, 40, 0.4, 10),
    "gpt6-astra": ("global.openai.gpt-6-astra", 10, 50, 1, 12.5),
    "fable5.2": ("global.anthropic.claude-fable-5-2", 8, 40, 0.2, 10),
    "fable5.1": ("global.anthropic.claude-fable-5-1", 10, 50, 0.25, 12.5),
    "opus5.5": ("global.anthropic.claude-opus-5-5", 4, 20, 0.2, 5),
}
DEFAULT_MODELS = tuple(MODELS)
MODELS.update(
    {
        "grok4.7": ("global.xai.grok-4.7", 2, 6, 0.5, 0),
        "kimi-k3.1-pro-highspeed": ("global.moonshotai.kimi-k3.1", 4, 20, 0.2, 5),
        "glm5.4": ("global.zai.glm-5.4", 1.4, 4.4, 0.26, 1.75),
        "haiku5.5": ("global.anthropic.claude-haiku-5-5", 0.1, 0.5, 0.01, 0.125),
    }
)
WORKERS = ("W1_MOMENTUM", "W2_REVERSAL")


def now():
    return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if isinstance(value, bytes):
        return {"encoding": "base64", "data": base64.b64encode(value).decode("ascii")}
    raise TypeError(f"Unsupported archive value: {type(value).__name__}")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2, allow_nan=False, default=json_default
        )
    )
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_data(campaign):
    """Freeze source files; change external daily views only in the copied DB."""
    import duckdb

    target = campaign / "data"
    manifest = target / "manifest.json"
    if manifest.exists():
        for entry in json.loads(manifest.read_text())["files"]:
            if digest(Path(entry["snapshot"])) != entry["sha256"]:
                raise RuntimeError("Frozen data checksum changed")
        return
    target.mkdir(parents=True, exist_ok=True)
    source = Path(os.environ["ALPHAFINDER_CLEAN_DIR"]).resolve()
    entries = []
    for name in ("us_equity_clean.duckdb", "daily_clean_all.parquet"):
        src, dst = source / name, target / name
        before = (src.stat().st_size, src.stat().st_mtime_ns)
        if dst.exists():
            raise RuntimeError(f"Incomplete data preparation: {dst}")
        if sys.platform == "darwin":
            subprocess.run(["cp", "-c", str(src), str(dst)], check=True)
        else:
            shutil.copy2(src, dst)
        if before != (src.stat().st_size, src.stat().st_mtime_ns):
            raise RuntimeError("Source changed while copying")
        entries.append(
            {
                "source": str(src),
                "snapshot": str(dst),
                "sourceSize": before[0],
                "sourceMtimeNs": before[1],
                "sourceSha256": digest(dst),
            }
        )
    db = target / "us_equity_clean.duckdb"
    con = duckdb.connect(str(db))
    parquet = str(target / "daily_clean_all.parquet").replace("'", "''")
    # The example database materializes daily_all. Keep this table on the private copy.
    if not con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name='daily_all'"
    ).fetchone()[0]:
        con.execute(
            f"CREATE OR REPLACE VIEW daily_all AS SELECT * FROM read_parquet('{parquet}')"
        )
    con.execute(
        f"CREATE OR REPLACE VIEW daily_clean AS SELECT * FROM read_parquet('{parquet}') WHERE is_clean"
    )
    con.execute("CHECKPOINT")
    con.close()
    for entry in entries:
        entry["sha256"] = digest(Path(entry["snapshot"]))
        Path(entry["snapshot"]).chmod(0o400)
    save(
        manifest,
        {
            "createdAt": now(),
            "files": entries,
            "note": "Frozen current data; original November file hashes were not archived. W1/W2 do not query intraday index views.",
        },
    )


def load_engine(campaign):
    os.environ["ALPHAFINDER_DUCKDB_PATH"] = str(
        campaign / "data/us_equity_clean.duckdb"
    )
    os.environ["ALPHAFINDER_PARQUET_PATH"] = str(
        campaign / "data/daily_clean_all.parquet"
    )
    os.environ.setdefault("POLARS_MAX_THREADS", "8")
    source = ROOT / "protocol/src"
    sys.path.insert(0, str(source))
    from alphafinder_research import orchestrator, llm_client, specs, ledger

    provenance = json.loads((ROOT / "protocol/source-provenance.json").read_text())
    for relative, expected in provenance["files"].items():
        if digest(source / relative) != expected:
            raise RuntimeError(f"Historical source changed: {relative}")
    # All groups must finish their requested ten trials instead of the normal
    # interactive five-consecutive-failures early stop.
    for worker in WORKERS:
        specs.WORKER_SPEC_MAP[worker] = replace(
            specs.WORKER_SPEC_MAP[worker], max_consecutive_failures=10
        )
    return orchestrator, llm_client, specs, ledger


def validate_reference(campaign):
    from alphafinder_research.gates import evaluate_candidate_funnel
    from alphafinder_research.specs import WORKER_SPEC_MAP

    trial = json.loads((ROOT / "protocol/reference.json").read_text())
    res = evaluate_candidate_funnel(
        expression=trial["expression"],
        hypothesis=trial["hypothesis"],
        spec=WORKER_SPEC_MAP["W2_REVERSAL"],
        existing_dir_hash_fn=lambda _: False,
        admitted_signals_cache={},
        n_global_trials_next=1,
        db_watermark="2026-11-25",
        indices_override=("SP500", "NDX100", "R2000"),
        strict_cost_gate=False,
    )
    pairs = {
        key: {"archived": trial[oldkey], "replayed": res.get("l1", {}).get(key)}
        for key, oldkey in [
            ("rankIc", "l1RankIc"),
            ("nwT", "l1NwT"),
            ("turnover", "l1Turnover"),
            ("breakevenBps", "l1BreakevenBps"),
        ]
    }
    report = {
        "reference": "F-W2-114",
        "status": res["status"],
        "metrics": pairs,
        "rejectCode": res.get("reject_code"),
        "createdAt": now(),
    }
    report["allMetricsMatch"] = all(
        v["archived"] == v["replayed"] for v in pairs.values()
    )
    save(campaign / "reference_replay.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


class BedrockTransport:
    def __init__(self, group, model_spec, profile, region):
        import boto3
        from botocore.config import Config

        self.group = group
        self.model, *self.prices = model_spec
        self.calls = []
        self.client = boto3.Session(profile_name=profile, region_name=region).client(
            "bedrock-runtime",
            config=Config(
                read_timeout=300, connect_timeout=20, retries={"max_attempts": 0}
            ),
        )

    def __call__(
        self, cfg, *, model, system_prompt, user_prompt, timeout=120, **kwargs
    ):
        request = {
            "modelId": self.model,
            "system": [{"text": system_prompt}],
            "messages": [{"role": "user", "content": [{"text": user_prompt}]}],
            "inferenceConfig": {"maxTokens": 8192},
        }
        if "anthropic" in self.model:
            request["additionalModelRequestFields"] = {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "medium"},
            }
        expected = getattr(self, "expected_first_request", None)
        if expected is not None:
            if request != expected:
                raise RuntimeError(
                    "Recovered request differs from the archived failed proposal"
                )
            self.expected_first_request = None
        index = len(self.calls) + 1
        record = {"call": index, "startedAt": now(), "request": request}
        self.calls.append(record)
        path = self.group / "calls" / f"{index:03d}.json"
        save(path, record)
        t0 = time.perf_counter()
        try:
            response = self.client.converse(**request)
            metadata = response.pop("ResponseMetadata", {})
            record.update(response=response, requestId=metadata.get("RequestId"))
            usage = response.get("usage", {})
            inp, out = usage.get("inputTokens", 0), usage.get("outputTokens", 0)
            read, write = (
                usage.get("cacheReadInputTokens", 0),
                usage.get("cacheWriteInputTokens", 0),
            )
            tier_multiplier = (
                5
                if "claude-haiku-5-5" in self.model and inp + read + write > 100000
                else 1
            )
            cost = (
                tier_multiplier
                * (
                    inp * self.prices[0]
                    + out * self.prices[1]
                    + read * self.prices[2]
                    + write * self.prices[3]
                )
                / 1e6
            )
            record["pricingTierMultiplier"] = tier_multiplier
            record["estimatedCostUsd"] = cost
            record["usage"] = usage
            text = "".join(
                block.get("text", "")
                for block in response.get("output", {})
                .get("message", {})
                .get("content", [])
            )
            if not text:
                raise RuntimeError(
                    f"No output text; stopReason={response.get('stopReason')}"
                )
            if response.get("stopReason") != "end_turn":
                raise RuntimeError(
                    f"Incomplete output; stopReason={response.get('stopReason')}"
                )
            return text, {
                "provider": "AMAZON_BEDROCK",
                "model": model,
                "promptTokens": inp + read + write,
                "completionTokens": out,
                "estimatedCostUsd": cost,
                "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
            }
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["finishedAt"] = now()
            record["latencyMs"] = round((time.perf_counter() - t0) * 1000, 1)
            save(path, record)


def run_group(
    campaign,
    slug,
    worker,
    profile,
    region,
    modules,
    *,
    target_rounds=10,
    resume_from=None,
    evaluator_endpoint=None,
    recover_failed=False,
):
    orch, llm, specs, ledger = modules
    group = campaign / "runs" / slug / worker
    result_path = group / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    blocked_path = campaign / "blocked_models.json"
    blocked = json.loads(blocked_path.read_text()) if blocked_path.exists() else {}
    if slug in blocked:
        result = {
            "status": "blocked",
            "error": blocked[slug],
            "model": MODELS[slug][0],
            "worker": worker,
            "roundsRequested": 10,
            "finishedAt": now(),
            "trials": [],
            "admittedFactors": [],
            "l3Reports": {},
            "actualCalls": 0,
            "totalEstimatedCostUsd": 0,
            "fallbackTrials": 0,
        }
        save(result_path, result)
        print(f"BLOCKED {slug} {worker}: {blocked[slug]}", flush=True)
        return result
    if (group / "ledger.sqlite").exists():
        raise RuntimeError(f"Partial group exists; refusing to overwrite {group}")
    group.mkdir(parents=True, exist_ok=True)
    baseline = None
    if resume_from is not None:
        from benchmark_continuation import fork_baseline

        baseline = fork_baseline(
            resume_from,
            group,
            MODELS[slug][0],
            worker,
            target_rounds,
            allow_failed=recover_failed,
        )
        save(
            group / "baseline_provenance.json",
            {
                "source": str(resume_from),
                "resultSha256": digest(resume_from / "result.json"),
                "inheritedTrials": len(baseline["trials"]),
                "targetRounds": target_rounds,
                "inheritedL3ExcludedFromMining": True,
            },
        )
    specs.WORKER_SPEC_MAP[worker] = replace(
        specs.WORKER_SPEC_MAP[worker], max_consecutive_failures=target_rounds
    )
    orch.PROJECTS_DIR = group / "projects"

    class IsolatedLedger(ledger.ResearchLedger):
        def __init__(self):
            super().__init__(group / "ledger.sqlite")

        def record_trial(self, data):
            trial_id = super().record_trial(data)
            save(
                group / "progress.json",
                {
                    "updatedAt": now(),
                    "model": slug,
                    "worker": worker,
                    "trials": self.get_trial_counts()["globalTrials"],
                    "targetRounds": target_rounds,
                    "lastStatus": data["status"],
                    "lastRejectCode": data.get("reject_code"),
                },
            )
            print(
                f"{slug} {worker} trial {trial_id}/{target_rounds}: {data['status']} {data.get('reject_code') or ''}",
                flush=True,
            )
            return trial_id

    class ProfileLlmConfig(llm.LlmConfig):
        def resolved_api_key(self):
            # The legacy gate only checks nonemptiness. The replacement transport
            # authenticates exclusively through boto3, never using this marker.
            return "AWS_SDK_PROFILE_AUTH"

    orch.ResearchLedger = IsolatedLedger
    transport = BedrockTransport(group, MODELS[slug], profile, region)
    llm._call_llm_with_usage = transport
    if recover_failed:
        from botocore.exceptions import (
            ConnectionClosedError,
            ReadTimeoutError,
            EndpointConnectionError,
        )

        transport.expected_first_request = baseline["_retryRequest"]

        def retry_network(*args, **kwargs):
            for attempt in range(3):
                try:
                    return transport(*args, **kwargs)
                except (
                    ConnectionClosedError,
                    ReadTimeoutError,
                    EndpointConnectionError,
                ):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)

        llm._call_llm_with_usage = retry_network

    def forbid_fallback(*args, **kwargs):
        raise RuntimeError(
            "Benchmark prohibits structured fallback after model failure"
        )

    llm._structured_refine_expression = forbid_fallback
    if evaluator_endpoint:
        # The frozen watermark is already verified by the shared service; avoid
        # four simultaneous catalog scans in lightweight model workers.
        orch.get_live_catalog_snapshot = lambda: {
            "watermark": {"dateEnd": "2026-11-25"}
        }
    engine = orch.MultiPodOrchestrator()
    engine._db_watermark = "2026-11-25"
    engine.llm_config = ProfileLlmConfig(
        provider="AMAZON_BEDROCK",
        planner_model=MODELS[slug][0],
        synthesizer_model=MODELS[slug][0],
        batch_size=1,
    )
    for wid in engine.pod_states:
        engine.configure_pod(
            wid,
            enabled=wid == worker,
            budget=target_rounds,
            universe_tier="BROAD_US",
            strict_cost_gate=False,
        )
    if evaluator_endpoint:
        from shared_benchmark_evaluator import attach_client

        attach_client(engine, orch, evaluator_endpoint)
    if baseline:
        from benchmark_continuation import restore_runtime, install_resumed_loop

        inherited = restore_runtime(engine, worker, target_rounds)
        if inherited != baseline["trials"]:
            raise RuntimeError(
                "Baseline trials changed during continuation preparation"
            )
        install_resumed_loop(engine, orch, group, save)
        hydrated = engine._ensure_admitted_signals_loaded(
            specs.WORKER_SPEC_MAP[worker].splits.generation_id
        )
        expected_ids = {f["factorId"] for f in baseline["admittedFactors"]}
        if set(hydrated) != expected_ids:
            raise RuntimeError(
                "Failed to restore the complete admitted signal correlation cache"
            )
        save(
            group / "progress.json",
            {
                "updatedAt": now(),
                "model": slug,
                "worker": worker,
                "trials": len(inherited),
                "targetRounds": target_rounds,
                "lastStatus": "RESUMED",
            },
        )
    started = now()
    start_clock = time.perf_counter()
    result = {
        "model": MODELS[slug][0],
        "worker": worker,
        "roundsRequested": target_rounds,
        "startedAt": started,
        "settings": specs.WORKER_SPEC_MAP[worker].to_api_dict(),
    }
    print(f"START {slug} {worker}", flush=True)
    try:
        asyncio.run(engine._run_single_pod(worker))
        state = engine.pod_states[worker]
        if state.status != "DONE" or state.used_budget != target_rounds:
            raise RuntimeError(f"{state.status}: {state.current_action}")
        l3 = {}
        result["l3Reports"] = l3
        # Holdout is opened only after all proposals and feedback rounds.
        for factor in engine.ledger.list_admitted_factors():
            fid = factor["factorId"]
            if baseline and fid in baseline.get("l3Reports", {}):
                l3[fid] = baseline["l3Reports"][fid]
                engine.ledger.update_factor_unlock(fid, tier="L3", report=l3[fid])
            else:
                l3[fid] = engine.unlock_human_gate(fid, "L3")
            save(group / "l3_reports.json", l3)
        result.update(status="completed", l3Reports=l3)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        trials = engine.ledger.list_worker_trials_chrono(worker, limit=100)
        result.update(
            finishedAt=now(),
            elapsedSec=round(time.perf_counter() - start_clock, 2),
            trials=trials,
            admittedFactors=engine.ledger.list_admitted_factors(),
            llmUsage=engine.ledger.get_llm_usage_summary(),
            actualCalls=len(transport.calls)
            + (baseline.get("actualCalls", 0) if baseline else 0),
            additionalCalls=len(transport.calls),
            baselineTrials=len(baseline["trials"]) if baseline else 0,
            additionalEstimatedCostUsd=sum(
                c.get("estimatedCostUsd", 0) for c in transport.calls
            ),
            totalEstimatedCostUsd=sum(
                c.get("estimatedCostUsd", 0) for c in transport.calls
            )
            + (baseline.get("totalEstimatedCostUsd", 0) if baseline else 0),
            fallbackTrials=sum(
                "STRUCTURED" in t.get("providerMode", "") for t in trials
            ),
            coldMemorySummary=engine.get_worker_cold_memory(worker),
            events=engine.ledger.list_events(limit=1000),
        )
        save(result_path, result)
        print(
            f"END {slug} {worker}: {result['status']}, {len(trials)} trials, {len(result['admittedFactors'])} admitted",
            flush=True,
        )
        # Release per-run signals and all panel caches before another group.
        engine._admitted_signals.clear()
    return result


def write_summary(campaign):
    rows = []
    for path in sorted((campaign / "runs").glob("*/*/result.json")):
        result = json.loads(path.read_text())
        rows.append(
            {
                "model": result["model"],
                "worker": result["worker"],
                "status": result["status"],
                "trials": len(result["trials"]),
                "admitted": len(result["admittedFactors"]),
                "l3Pass": sum(
                    x["status"] == "PASS" for x in result.get("l3Reports", {}).values()
                ),
                "calls": result["actualCalls"],
                "estimatedCostUsd": result["totalEstimatedCostUsd"],
                "resultPath": str(path.relative_to(campaign)),
            }
        )
    save(campaign / "summary.json", {"updatedAt": now(), "groups": rows})
    lines = [
        "# Bedrock W1/W2 benchmark",
        "",
        "| Model | Worker | Status | Trials | Admitted | L3 PASS | Calls | Est. USD |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['worker']} | {r['status']} | {r['trials']} | {r['admitted']} | {r['l3Pass']} | {r['calls']} | {r['estimatedCostUsd']:.4f} |"
        )
    (campaign / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, default=ROOT / "var/benchmarks/new")
    parser.add_argument("--profile", default=os.getenv("AWS_PROFILE", "default"))
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument(
        "--allow-paid-calls",
        action="store_true",
        help="Enable billable provider requests",
    )
    parser.add_argument("--validate-only", action="store_true")
    model_args = parser.add_mutually_exclusive_group()
    model_args.add_argument("--model", choices=MODELS)
    model_args.add_argument("--models", choices=MODELS, nargs="+")
    parser.add_argument("--worker", choices=WORKERS)
    parser.add_argument(
        "--parallel", type=int, choices=(1, 2, 3, 4, 5, 6, 8), default=1
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--target-rounds", type=int, choices=(10, 30), default=10)
    parser.add_argument("--resume-map", type=Path)
    parser.add_argument("--shared-evaluator", action="store_true")
    parser.add_argument("--evaluator-endpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--recover-failed", action="store_true")
    args = parser.parse_args()
    if not args.validate_only and not args.allow_paid_calls:
        parser.error("Choose --validate-only or explicitly enable --allow-paid-calls")
    if args.recover_failed and not args.resume_map:
        parser.error("--recover-failed requires --resume-map")
    if args.parallel == 8 and not args.shared_evaluator:
        parser.error("Eight-way model concurrency requires --shared-evaluator")
    selected_models = (
        [args.model]
        if args.model
        else list(dict.fromkeys(args.models or DEFAULT_MODELS))
    )
    selected_workers = [args.worker] if args.worker else list(WORKERS)
    campaign = args.campaign.resolve()
    campaign.mkdir(parents=True, exist_ok=True)
    if args.child and (not args.model or not args.worker):
        parser.error("--child requires --model and --worker")
    lock_path = campaign / "campaign.lock"
    if args.child:
        lock_path = campaign / "locks" / f"{args.model}_{args.worker}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a")
    # A group may be expedited by an external child while still queued in the
    # controller. Wait for that child, then reuse its saved result, never rerun.
    fcntl.flock(lock, fcntl.LOCK_EX if args.child else fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not args.evaluator_endpoint:
        prepare_data(campaign)
    modules = load_engine(campaign)
    if not (campaign / "reference_replay.json").exists():
        validate_reference(campaign)
    if args.validate_only:
        return
    if args.child:
        sources = json.loads(args.resume_map.read_text()) if args.resume_map else {}
        resume_from = (
            Path(sources[args.model]) / "runs" / args.model / args.worker
            if sources
            else None
        )
        result = run_group(
            campaign,
            args.model,
            args.worker,
            args.profile,
            args.region,
            modules,
            target_rounds=args.target_rounds,
            resume_from=resume_from,
            evaluator_endpoint=args.evaluator_endpoint,
            recover_failed=args.recover_failed,
        )
        raise SystemExit(0 if result["status"] == "completed" else 1)
    manifest = campaign / "manifest.json"
    if not manifest.exists():
        save(
            manifest,
            {
                "createdAt": now(),
                "models": {m: MODELS[m] for m in selected_models},
                "profile": args.profile,
                "region": args.region,
                "roundsPerWorker": args.target_rounds,
                "workers": selected_workers,
                "batchSize": 1,
                "strictCostGate": False,
                "universe": "BROAD_US",
                "earlyStopFailures": args.target_rounds,
                "automaticFallback": False,
                "continuationSources": json.loads(args.resume_map.read_text())
                if args.resume_map
                else None,
                "parallelProcesses": args.parallel,
                "sharedEvaluator": args.shared_evaluator,
                "recoverFailedConnections": args.recover_failed,
                "computeConcurrency": 1 if args.shared_evaluator else args.parallel,
                "l3OpenedAfterMining": True,
                "l4Opened": False,
                "transportDifferences": [
                    "Gemini thinkingBudget=3072/2048 is not supported by these Bedrock models.",
                    "Non-Anthropic models use provider-default reasoning; Anthropic uses adaptive medium.",
                    "Temperature omitted: Astra rejects temperature; all output caps are 8192.",
                    "Transport timeout=300s; recovered proposal parser has one attempt, then fallback is blocked.",
                    "Costs use Bedrock catalog pricing and SDK token counts, not legacy estimates.",
                ],
                "runnerSha256": digest(Path(__file__)),
            },
        )
    tasks = [(slug, worker) for worker in selected_workers for slug in selected_models]
    evaluator = None
    if args.shared_evaluator:
        from shared_benchmark_evaluator import EvaluatorProcess

        evaluator = EvaluatorProcess(campaign)
        atexit.register(evaluator.close)
    if args.parallel > 1:

        def child(task):
            slug, worker = task
            log = campaign / "logs" / f"{slug}_{worker}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"LAUNCH {slug} {worker}", flush=True)
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--campaign",
                str(campaign),
                "--profile",
                args.profile,
                "--region",
                args.region,
                "--model",
                slug,
                "--worker",
                worker,
                "--child",
                "--allow-paid-calls",
                "--target-rounds",
                str(args.target_rounds),
            ]
            if args.resume_map:
                command += ["--resume-map", str(args.resume_map.resolve())]
            if evaluator:
                command += ["--evaluator-endpoint", str(evaluator.endpoint)]
            if args.recover_failed:
                command += ["--recover-failed"]
            threads = "2" if args.parallel >= 3 else "4"
            env = {
                **os.environ,
                "POLARS_MAX_THREADS": threads,
                "OMP_NUM_THREADS": threads,
            }
            with log.open("a") as output:
                rc = subprocess.run(
                    command, stdout=output, stderr=subprocess.STDOUT, env=env
                ).returncode
            return slug, worker, rc

        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(child, task) for task in tasks]
            for future in as_completed(futures):
                slug, worker, rc = future.result()
                print(f"FINISH {slug} {worker}: exit={rc}", flush=True)
                write_summary(campaign)
    else:
        for slug, worker in tasks:
            sources = json.loads(args.resume_map.read_text()) if args.resume_map else {}
            resume_from = (
                Path(sources[slug]) / "runs" / slug / worker if sources else None
            )
            run_group(
                campaign,
                slug,
                worker,
                args.profile,
                args.region,
                modules,
                target_rounds=args.target_rounds,
                resume_from=resume_from,
                evaluator_endpoint=evaluator.endpoint if evaluator else None,
                recover_failed=args.recover_failed,
            )
            write_summary(campaign)
    rows = write_summary(campaign)
    if evaluator:
        evaluator.close()
        atexit.unregister(evaluator.close)
    expected = {(MODELS[m][0], w) for m, w in tasks}
    relevant = [r for r in rows if (r["model"], r["worker"]) in expected]
    if len(relevant) == len(expected) and all(
        r["status"] == "completed" and r["trials"] == args.target_rounds
        for r in relevant
    ):
        save(
            campaign / "ALL_DONE.json",
            {
                "completedAt": now(),
                "groups": len(expected),
                "trials": args.target_rounds * len(expected),
            },
        )
    else:
        save(
            campaign / "RUN_FINISHED.json",
            {
                "finishedAt": now(),
                "requestedGroups": len(expected),
                "completedGroups": sum(r["status"] == "completed" for r in relevant),
                "blockedGroups": sum(r["status"] == "blocked" for r in relevant),
                "completedTrials": sum(r["trials"] for r in relevant),
            },
        )
        print("Campaign has partial/failed groups; see summary.json", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
