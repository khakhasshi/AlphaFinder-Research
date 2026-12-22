"""Single-compute evaluator with immutable shared panels and scoped correlations.

Only model-independent numeric signals are cached. Each request supplies its
own ledger's admitted IDs and trial counts; another group's candidates or
feedback cannot enter the evaluation. The local authenticated RPC returns
small diagnostics, never multi-million-row frames, to the model workers.
"""

from collections import OrderedDict
import argparse
import gc
import hashlib
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import threading

from bedrock_factor_benchmark import load_engine, now, prepare_data, save


class SignalCache:
    def __init__(self, max_bytes=256 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0
        self.lock = threading.RLock()

    def get(self, key, build):
        with self.lock:
            return self._get(key, build)

    def _get(self, key, build):
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key][0]
        self.misses += 1
        value = build()
        self.put(key, value)
        return value

    def put(self, key, value):
        with self.lock:
            return self._put(key, value)

    def _put(self, key, value):
        if key in self.items:
            _, size = self.items.pop(key)
            self.bytes -= size
        size = value.estimated_size()
        while self.items and self.bytes + size > self.max_bytes:
            _, (_, evicted) = self.items.popitem(last=False)
            self.bytes -= evicted
        if size <= self.max_bytes:
            self.items[key] = value, size
            self.bytes += size


def signal_key(factor, spec):
    return (
        spec.splits.generation_id,
        spec.splits.l1_train_start,
        spec.splits.l2_val_end,
        tuple(factor["indices"]),
        factor["expression"],
    )


def training_factor(factor):
    # Strict allowlist excludes inherited L3/L4 reports and unlock flags.
    keys = (
        "factorId",
        "workerId",
        "generationId",
        "expression",
        "direction",
        "indices",
    )
    return {key: factor[key] for key in keys}


class SharedEvaluator:
    def __init__(self, campaign, threads=2):
        self.campaign = campaign
        load_engine(campaign)
        from alphafinder_research import gates
        from alphafinder.data import catalog, loader

        self.gates, self.loader = gates, loader
        original = catalog.open_readonly_connection
        scratch = campaign / "evaluator_scratch"
        scratch.mkdir(exist_ok=True)

        def bounded_connection():
            con = original()
            con.execute(f"SET threads={int(threads)}")
            con.execute("SET memory_limit='3GB'")
            con.execute("SET temp_directory='" + str(scratch).replace("'", "''") + "'")
            return con

        catalog.open_readonly_connection = bounded_connection
        loader.open_readonly_connection = bounded_connection
        gates.open_readonly_connection = bounded_connection
        # Single-flight panel construction avoids four cache misses loading
        # four identical panels at startup. Evaluation itself runs concurrently.
        panel_lock = threading.RLock()
        original_prepare = gates.prepare_research_panel

        def prepare_once(*args, **kwargs):
            with panel_lock:
                return original_prepare(*args, **kwargs)

        gates.prepare_research_panel = prepare_once
        # The default holds about one full-market signal. A replay with several
        # admitted factors may opt into a larger numeric-only cache.
        cache_mib = int(os.environ.get("ALPHAFINDER_SIGNAL_CACHE_MIB", "256"))
        if cache_mib <= 0:
            raise ValueError("ALPHAFINDER_SIGNAL_CACHE_MIB must be positive")
        self.cache = SignalCache(max_bytes=cache_mib * 1024 * 1024)
        self.requests = 0

    def admitted(self, request):
        spec = request["spec"]
        local = {}
        for factor in request["admitted"]:
            if (
                factor["workerId"] != spec.worker_id
                or factor["generationId"] != spec.splits.generation_id
            ):
                raise ValueError("Admitted factor worker/generation mismatch")

            def build(factor=factor):
                c = self.gates.compile_market_dsl(
                    factor["expression"],
                    spec.splits.l1_train_start,
                    spec.splits.l2_val_end,
                )
                if not c.ok:
                    raise ValueError("Stored admitted expression no longer compiles")
                panel, _ = self.gates.prepare_research_panel(
                    spec,
                    {f.name for f in c.fields_used},
                    c.warmup_days,
                    end_date_override=spec.splits.l2_val_end,
                    indices_override=tuple(factor["indices"]),
                )
                return self.gates.execute_compiled_dsl(panel, c, output_col="signal")

            signal = self.cache.get(signal_key(factor, spec), build)
            local[factor["factorId"]] = (spec.splits.generation_id, signal)
        return local

    def dispatch(self, request):
        self.requests += 1
        op = request["op"]
        if op == "prime":
            return list(self.admitted(request))
        if op == "evaluate":
            allowed = self.admitted(request)
            hashes = set(request["dirHashes"])
            result = self.gates.evaluate_candidate_funnel(
                expression=request["expression"],
                hypothesis=request["hypothesis"],
                spec=request["spec"],
                existing_dir_hash_fn=hashes.__contains__,
                admitted_signals_cache=allowed,
                n_global_trials_next=request["nGlobalNext"],
                db_watermark=request["watermark"],
                indices_override=tuple(request["indices"]),
                strict_cost_gate=request["strictCostGate"],
            )
            # No stateful admissions here: future allowed sets must always come
            # from the requesting worker's ledger, never from server cache keys.
            signal = result.pop("signal_df", None)
            if signal is not None:
                self.cache.put(
                    signal_key(
                        {
                            "indices": request["indices"],
                            "expression": request["expression"],
                        },
                        request["spec"],
                    ),
                    signal,
                )
            return result
        if op == "holdout":
            if (
                request["completedTrials"] != request["targetRounds"]
                or request["tier"] != "L3"
            ):
                raise ValueError("Only post-mining L3 evaluation is permitted")
            return self.gates.evaluate_human_gate_blind_tier(
                request["factor"], request["spec"], "L3"
            )
        if op == "health":
            return {"campaign": str(self.campaign), "requests": self.requests}
        raise ValueError("Unknown evaluator operation")

    def trim(self):
        # Keep one canonical training panel. Loader intermediates and L3 panels
        # are temporary; they must not accumulate once a request is finished.
        self.loader._PANEL_CACHE.clear()
        while len(self.gates._PANEL_CACHE) > 1:
            self.gates._PANEL_CACHE.pop(next(iter(self.gates._PANEL_CACHE)))
        gc.collect()


class EvaluatorClient:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def call(self, request):
        data = json.loads(self.endpoint.read_text())
        with Client(
            tuple(data["address"]), authkey=bytes.fromhex(data["authkey"])
        ) as conn:
            conn.send(request)
            if not conn.poll(1800):
                raise TimeoutError("Shared evaluator did not answer within 30 minutes")
            reply = conn.recv()
        if not reply["ok"]:
            raise RuntimeError("Shared evaluator: " + reply["error"])
        return reply["result"]


def attach_client(engine, module, endpoint):
    client = EvaluatorClient(endpoint)
    group_id = str(engine.ledger.db_path)

    def allowed(spec):
        return [
            training_factor(f)
            for f in engine.ledger.list_admitted_factors()
            if f["generationId"] == spec.splits.generation_id
            and f["workerId"] == spec.worker_id
        ]

    def hydrate(self, generation):
        spec = next(
            s
            for s in module.WORKER_SPEC_MAP.values()
            if s.splits.generation_id == generation
            and self.pod_states[s.worker_id].enabled
        )
        ids = client.call(
            {"op": "prime", "group": group_id, "spec": spec, "admitted": allowed(spec)}
        )
        return dict.fromkeys(ids)

    def evaluate(self, spec, expr, hypothesis, indices, strict_cost_gate):
        return client.call(
            {
                "op": "evaluate",
                "group": group_id,
                "spec": spec,
                "expression": expr,
                "hypothesis": hypothesis,
                "indices": indices,
                "strictCostGate": strict_cost_gate,
                "admitted": allowed(spec),
                "dirHashes": [
                    t["dirHash"] for t in self.ledger.list_trials(limit=1000)
                ],
                "nGlobalNext": self.ledger.get_trial_counts()["globalTrials"] + 1,
                "watermark": self._db_watermark,
            }
        )

    def holdout(self, factor_id, tier):
        factor = self.ledger.get_admitted_factor(factor_id)
        spec = module.WORKER_SPEC_MAP[factor["workerId"]]
        state = self.pod_states[spec.worker_id]
        report = client.call(
            {
                "op": "holdout",
                "group": group_id,
                "factor": training_factor(factor),
                "spec": spec,
                "tier": tier,
                "completedTrials": state.used_budget,
                "targetRounds": state.budget,
            }
        )
        self.ledger.update_factor_unlock(factor_id, tier=tier, report=report)
        self.ledger.log_event(
            "HUMAN_GATE_B", "INFO", f"{factor_id} {tier} {report['status']}"
        )
        return report

    engine._ensure_admitted_signals_loaded = types.MethodType(hydrate, engine)
    engine._eval_with_semaphore = types.MethodType(evaluate, engine)
    engine.unlock_human_gate = types.MethodType(holdout, engine)


class EvaluatorProcess:
    def __init__(self, campaign):
        self.campaign = campaign
        self.endpoint = campaign / "evaluator.endpoint.secret.json"
        self.log = (campaign / "evaluator.log").open("a")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--campaign",
                str(campaign),
            ],
            env={**os.environ, "POLARS_MAX_THREADS": "2", "OMP_NUM_THREADS": "2"},
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
        )
        ready = self.process.stdout.readline().strip()
        if ready != "READY":
            self.process.wait()
            raise RuntimeError("Evaluator failed to initialize; see evaluator.log")

    def close(self):
        if self.process.poll() is None:
            try:
                EvaluatorClient(self.endpoint).call({"op": "shutdown"})
                self.process.wait(timeout=30)
            except Exception:
                self.process.terminate()
        self.log.close()


def serve(campaign):
    prepare_data(campaign)
    try:
        os.nice(5)
    except OSError:
        pass
    evaluator = SharedEvaluator(campaign)
    auth = os.urandom(32)
    endpoint = campaign / "evaluator.endpoint.secret.json"
    with Listener(("127.0.0.1", 0), authkey=auth, backlog=16) as listener:
        fd = os.open(endpoint, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump({"address": listener.address, "authkey": auth.hex()}, stream)
        print("READY", flush=True)
        while True:
            with listener.accept() as conn:
                request = conn.recv()
                if request["op"] == "shutdown":
                    conn.send({"ok": True, "result": None})
                    break
                start = time.perf_counter()
                save(
                    campaign / "evaluator_status.json",
                    {
                        "updatedAt": now(),
                        "state": "computing",
                        "op": request["op"],
                        "group": request.get("group"),
                        "computeConcurrency": 1,
                    },
                )
                try:
                    result = evaluator.dispatch(request)
                    conn.send({"ok": True, "result": result})
                except Exception as exc:
                    conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                evaluator.trim()
                status = {
                    "updatedAt": now(),
                    "state": "idle",
                    "lastOp": request["op"],
                    "elapsedSec": round(time.perf_counter() - start, 2),
                    "requests": evaluator.requests,
                    "trainingPanels": len(evaluator.gates._PANEL_CACHE),
                    "signalCacheBytes": evaluator.cache.bytes,
                    "signalCacheHits": evaluator.cache.hits,
                    "signalCacheMisses": evaluator.cache.misses,
                    "computeConcurrency": 1,
                    "polarsThreads": 2,
                    "duckdbThreads": 2,
                }
                save(campaign / "evaluator_status.json", status)
                with (campaign / "evaluator_requests.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps({**status, "group": request.get("group")}) + "\n"
                    )
    endpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True, type=Path)
    args = parser.parse_args()
    serve(args.campaign.resolve())
