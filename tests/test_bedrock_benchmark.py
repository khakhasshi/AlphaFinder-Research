"""Benchmark integrity: calls are auditable even when parsing cannot proceed."""

import importlib.util
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "bedrock_benchmark",
    Path(__file__).resolve().parents[1] / "scripts/bedrock_factor_benchmark.py",
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def transport(tmp_path, response=None, error=None):
    obj = benchmark.BedrockTransport.__new__(benchmark.BedrockTransport)
    obj.group = tmp_path
    obj.model = "global.openai.gpt-6.3-astra"
    obj.prices = [8, 40, 0.4, 10]
    obj.calls = []

    def converse(**kwargs):
        assert "temperature" not in kwargs["inferenceConfig"]
        assert kwargs["system"] == [{"text": "unchanged system"}]
        if error:
            raise error
        return response

    obj.client = SimpleNamespace(converse=converse)
    return obj


def test_usage_and_raw_response_preserved(tmp_path):
    obj = transport(
        tmp_path,
        response={
            "output": {"message": {"content": [{"text": '{"proposals":[]}'}]}},
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 1000,
                "outputTokens": 100,
                "cacheReadInputTokens": 200,
                "cacheWriteInputTokens": 300,
            },
            "ResponseMetadata": {"RequestId": "request-1"},
        },
    )
    text, usage = obj(
        None, model=obj.model, system_prompt="unchanged system", user_prompt="test"
    )
    assert text == '{"proposals":[]}'
    assert usage["promptTokens"] == 1500
    assert usage["estimatedCostUsd"] == pytest.approx(0.01508)
    record = json.loads((tmp_path / "calls/001.json").read_text())
    assert record["requestId"] == "request-1"
    assert record["response"]["usage"]["outputTokens"] == 100


def test_api_failure_is_saved_and_raised(tmp_path):
    obj = transport(tmp_path, error=RuntimeError("service unavailable"))
    with pytest.raises(RuntimeError, match="service unavailable"):
        obj(None, model=obj.model, system_prompt="unchanged system", user_prompt="test")
    assert (
        "service unavailable"
        in json.loads((tmp_path / "calls/001.json").read_text())["error"]
    )


def test_truncated_output_not_accepted_as_a_proposal(tmp_path):
    obj = transport(
        tmp_path,
        response={
            "output": {"message": {"content": [{"text": '{"expression":"x"}'}]}},
            "stopReason": "max_tokens",
            "usage": {"inputTokens": 100, "outputTokens": 8192},
        },
    )
    with pytest.raises(RuntimeError, match="Incomplete output"):
        obj(None, model=obj.model, system_prompt="unchanged system", user_prompt="test")
    record = json.loads((tmp_path / "calls/001.json").read_text())
    assert record["estimatedCostUsd"] > 0
    assert record["response"]["stopReason"] == "max_tokens"


def test_binary_bedrock_reasoning_survives_archive(tmp_path):
    opaque = b"\x00\xff\x81binary-reasoning"
    obj = transport(
        tmp_path,
        response={
            "output": {
                "message": {
                    "content": [
                        {"reasoningContent": {"redactedContent": opaque}},
                        {"text": '{"proposals":[]}'},
                    ]
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 200},
        },
    )
    text, _ = obj(
        None, model=obj.model, system_prompt="unchanged system", user_prompt="test"
    )
    assert text == '{"proposals":[]}'
    record = json.loads((tmp_path / "calls/001.json").read_text())
    encoded = record["response"]["output"]["message"]["content"][0]["reasoningContent"][
        "redactedContent"
    ]
    assert encoded["encoding"] == "base64"
    assert base64.b64decode(encoded["data"]) == opaque


def test_permission_block_records_no_model_trials(tmp_path):
    (tmp_path / "blocked_models.json").write_text(
        json.dumps({"glm5.4": "AccessDeniedException: account access unavailable"})
    )
    result = benchmark.run_group(
        tmp_path, "glm5.4", "W1_MOMENTUM", "profile", "region", (None, None, None, None)
    )
    assert result["status"] == "blocked"
    assert result["trials"] == []
    assert result["actualCalls"] == 0
    assert not (tmp_path / "runs/glm5.4/W1_MOMENTUM/ledger.sqlite").exists()


def test_default_campaign_model_set_is_unchanged():
    assert len(benchmark.DEFAULT_MODELS) == 6
    assert "grok4.7" not in benchmark.DEFAULT_MODELS
    assert all(
        m in benchmark.MODELS for m in ["grok4.7", "kimi-k3.1-pro-highspeed", "glm5.4"]
    )


def test_joined_completed_group_does_not_restart_models_or_evaluator(tmp_path):
    group = tmp_path / "runs/fable5.2/W1_MOMENTUM"
    group.mkdir(parents=True)
    completed = {
        "status": "completed",
        "trials": [{"trialId": i} for i in range(1, 31)],
    }
    (group / "result.json").write_text(json.dumps(completed))
    result = benchmark.run_group(
        tmp_path,
        "fable5.2",
        "W1_MOMENTUM",
        "profile",
        "region",
        (None, None, None, None),
        target_rounds=30,
        evaluator_endpoint=tmp_path / "nonexistent",
    )
    assert result == completed
    assert not (group / "calls").exists()
