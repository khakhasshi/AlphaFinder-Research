"""Cache reuse must never turn into cross-experiment admissions or feedback."""

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shared_benchmark_evaluator import SharedEvaluator, SignalCache, training_factor


class Signal:
    def estimated_size(self):
        return 40


def test_numeric_lru_is_bounded():
    cache = SignalCache(max_bytes=80)
    a, b, c = Signal(), Signal(), Signal()
    cache.put("a", a)
    cache.put("b", b)
    assert cache.get("a", lambda: None) is a
    cache.put("c", c)
    assert list(cache.items) == ["a", "c"]
    assert cache.bytes == 80


def test_training_allowlist_drops_holdout_fields():
    factor = dict(
        factorId="f1",
        workerId="W1",
        generationId="g",
        expression="x",
        direction=1,
        indices=["SP500"],
        l3Report={"secretScore": 123},
        l4Report={"secretScore": 456},
        l3Unlocked=True,
    )
    safe = training_factor(factor)
    assert not any(k.startswith(("l3", "l4")) for k in safe)
    assert len(safe) == 6


def test_cached_signal_does_not_admit_it_to_another_group():
    e = SharedEvaluator.__new__(SharedEvaluator)
    e.cache = SignalCache()
    e.requests = 0
    spec = SimpleNamespace(
        worker_id="W1",
        splits=SimpleNamespace(generation_id="g", l1_train_start="a", l2_val_end="b"),
    )
    factor = dict(
        factorId="A-factor",
        workerId="W1",
        generationId="g",
        expression="x",
        indices=["SP500"],
    )
    seen = []

    def evaluate(**kwargs):
        seen.append(set(kwargs["admitted_signals_cache"]))
        return {"status": "test"}

    e.gates = SimpleNamespace(
        compile_market_dsl=lambda *a: SimpleNamespace(
            ok=True, fields_used=[], warmup_days=0
        ),
        prepare_research_panel=lambda *a, **kw: (None, None),
        execute_compiled_dsl=lambda *a, **kw: Signal(),
        evaluate_candidate_funnel=evaluate,
    )
    assert e.dispatch({"op": "prime", "spec": spec, "admitted": [factor]}) == [
        "A-factor"
    ]
    common = dict(
        op="evaluate",
        spec=spec,
        expression="z",
        hypothesis="h",
        dirHashes=[],
        nGlobalNext=1,
        watermark="w",
        indices=["SP500"],
        strictCostGate=False,
    )
    e.dispatch({**common, "group": "B", "admitted": []})
    e.dispatch({**common, "group": "A", "admitted": [factor]})
    assert seen == [set(), {"A-factor"}]
    assert e.cache.hits == 1


def test_four_threads_build_identical_signal_once():
    from concurrent.futures import ThreadPoolExecutor
    import time

    cache = SignalCache()
    built = []

    def build():
        time.sleep(0.01)
        built.append(1)
        return Signal()

    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda _: cache.get("same", build), range(4)))
    assert len(built) == 1
    assert all(v is values[0] for v in values)
    assert cache.hits == 3


def test_four_model_slots_release_on_saved_result(tmp_path):
    from upgrade_evaluator_four import GroupSlots

    slots = GroupSlots(4)
    groups = []
    for i in range(5):
        d = tmp_path / str(i)
        d.mkdir()
        groups.append(str(d / "ledger.sqlite"))
    assert all(slots.admit(g) for g in groups[:4])
    assert not slots.admit(groups[4])
    (tmp_path / "0/result.json").write_text('{"status":"completed"}')
    assert slots.admit(groups[4])
    assert len(slots.active) == 4
