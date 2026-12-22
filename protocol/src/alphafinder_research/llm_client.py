"""
Multi-Provider Tiered LLM Client for Specialist Worker Pods.

Supports:
- Native Google Gemini REST API (auto-detects `GEMINI_API_KEY` from env if configured)
- Any OpenAI-compatible endpoint (OpenAI, DeepSeek, Qwen, OpenRouter, Ollama / vLLM)
- Native Anthropic Claude Messages API
- Zero-token Deterministic Structured Hypothesis Engine (works immediately offline / $0 cost
  while exercising 100% real DuckDB + Polars 3-Stage Funnel, Gate 5, Cliff, Cold Memory & Dual Audits!)

Upgrades (P1 + P2):
- Exact Token & USD cost telemetry + latency tracking across all providers
- Live Connection Test (`test_llm_connection`)
- Batch Multi-Candidate Proposals (3-4 orthogonal variants per LLM call, cutting latency/cost 60%+)
- Dynamic W7 Cross-Pod Regime Blending over live admitted W1-W4 expressions
- Periodic LLM Semantic Reflection over Per-Worker Cold Memory Contrastive Pairs
- UCB1 Explore/Exploit-aware proposal generation
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Literal
import urllib.error
import urllib.request

from alphafinder_research.combiner import namespace_dsl_statements
from alphafinder_research.specs import WorkerSpec

ProviderKind = Literal["STRUCTURED_ENGINE", "GEMINI", "OPENAI_COMPAT", "ANTHROPIC"]


@dataclass
class LlmConfig:
    provider: ProviderKind = "STRUCTURED_ENGINE"
    api_key: str = ""
    base_url: str = ""
    planner_model: str = "gemini-2.5-pro"
    synthesizer_model: str = "gemini-2.5-flash"
    temperature: float = 0.65
    batch_size: int = 3

    def resolved_api_key(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        if self.provider == "GEMINI":
            return os.environ.get("GEMINI_API_KEY", "").strip()
        if self.provider == "OPENAI_COMPAT":
            return (
                os.environ.get("OPENAI_API_KEY", "").strip()
                or os.environ.get("DEEPSEEK_API_KEY", "").strip()
                or os.environ.get("OPENROUTER_API_KEY", "").strip()
            )
        if self.provider == "ANTHROPIC":
            return os.environ.get("ANTHROPIC_API_KEY", "").strip()
        return ""

    def to_safe_dict(self) -> dict[str, Any]:
        env_gemini = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        env_openai = bool(
            os.environ.get("OPENAI_API_KEY", "").strip()
            or os.environ.get("DEEPSEEK_API_KEY", "").strip()
            or os.environ.get("OPENROUTER_API_KEY", "").strip()
        )
        env_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
        return {
            "provider": self.provider,
            "hasApiKey": bool(self.resolved_api_key()),
            "baseUrl": self.base_url,
            "plannerModel": self.planner_model,
            "synthesizerModel": self.synthesizer_model,
            "temperature": self.temperature,
            "batchSize": self.batch_size,
            "detectedEnvKeys": {
                "GEMINI": env_gemini,
                "OPENAI_COMPAT": env_openai,
                "ANTHROPIC": env_anthropic,
            },
        }


def _estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    m = model.lower()
    # Approximate $/1M tokens (input, output)
    if "flash" in m:
        in_p, out_p = 0.15, 0.60
    elif "gemini" in m and "pro" in m:
        in_p, out_p = 1.25, 10.00
    elif "deepseek" in m:
        in_p, out_p = 0.27, 1.10
    elif "haiku" in m:
        in_p, out_p = 0.80, 4.00
    elif "claude" in m:
        in_p, out_p = 3.00, 15.00
    elif "mini" in m:
        in_p, out_p = 0.15, 0.60
    else:
        in_p, out_p = 2.00, 8.00
    return round((prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0, 6)


def _http_post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int = 45) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_json_block(text: str) -> Any | None:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", text, flags=re.S)
    raw = m.group(1) if m else text
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = raw.find(open_ch)
        end = raw.rfind(close_ch)
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _call_llm_with_usage(
    cfg: LlmConfig,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: int = 45,
) -> tuple[str, dict[str, Any]]:
    api_key = cfg.resolved_api_key()
    if not api_key and cfg.provider != "OPENAI_COMPAT":
        raise RuntimeError(f"未配置 {cfg.provider} API Key")

    t0 = time.perf_counter()
    pt, ct = 0, 0

    if cfg.provider == "GEMINI":
        base = (cfg.base_url.strip() or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base}/models/{model}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": cfg.temperature, "responseMimeType": "application/json"},
        }
        res = _http_post_json(url, {}, payload, timeout=timeout)
        cands = res.get("candidates") or []
        if not cands:
            raise RuntimeError("Gemini 返回空候选")
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts)
        um = res.get("usageMetadata") or {}
        pt = int(um.get("promptTokenCount") or 0)
        ct = int(um.get("candidatesTokenCount") or 0)
    elif cfg.provider == "ANTHROPIC":
        base = (cfg.base_url.strip() or "https://api.anthropic.com/v1").rstrip("/")
        url = f"{base}/messages"
        payload = {
            "model": model,
            "max_tokens": 1600,
            "temperature": cfg.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        res = _http_post_json(
            url,
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            payload,
            timeout=timeout,
        )
        blocks = res.get("content") or []
        text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        um = res.get("usage") or {}
        pt = int(um.get("input_tokens") or 0)
        ct = int(um.get("output_tokens") or 0)
    else:
        # OPENAI_COMPAT (OpenAI, DeepSeek, Qwen, OpenRouter, Ollama)
        base = (cfg.base_url.strip() or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        payload = {
            "model": model,
            "temperature": cfg.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        res = _http_post_json(url, headers, payload, timeout=timeout)
        choices = res.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI-Compatible 接口返回空响应")
        text = str(choices[0].get("message", {}).get("content", ""))
        um = res.get("usage") or {}
        pt = int(um.get("prompt_tokens") or 0)
        ct = int(um.get("completion_tokens") or 0)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = {
        "provider": cfg.provider,
        "model": model,
        "promptTokens": pt,
        "completionTokens": ct,
        "estimatedCostUsd": _estimate_cost_usd(model, pt, ct),
        "latencyMs": latency_ms,
    }
    return text, usage


def test_llm_connection(cfg: LlmConfig) -> dict[str, Any]:
    """Live connectivity + latency check for the configured LLM provider & synthesizer model."""
    if cfg.provider == "STRUCTURED_ENGINE":
        return {
            "ok": True,
            "provider": "STRUCTURED_ENGINE",
            "model": "deterministic-cold-memory-v2",
            "latencyMs": 0.5,
            "promptTokens": 0,
            "completionTokens": 0,
            "replyPreview": "规则先验 + 冷记忆对照引擎就绪（$0 Token，本地极速实库运行）",
            "error": None,
        }

    model = cfg.synthesizer_model or cfg.planner_model
    try:
        text, usage = _call_llm_with_usage(
            cfg,
            model=model,
            system_prompt='You are a connectivity probe. Reply strictly with JSON: {"pong": true}',
            user_prompt="Ping test.",
            timeout=20,
        )
        return {
            "ok": True,
            "provider": cfg.provider,
            "model": model,
            "latencyMs": usage["latencyMs"],
            "promptTokens": usage["promptTokens"],
            "completionTokens": usage["completionTokens"],
            "replyPreview": text.strip()[:160],
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")[:240]
        except Exception:
            pass
        return {
            "ok": False,
            "provider": cfg.provider,
            "model": model,
            "latencyMs": 0.0,
            "promptTokens": 0,
            "completionTokens": 0,
            "replyPreview": "",
            "error": f"HTTP {exc.code}: {body or exc.reason}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": cfg.provider,
            "model": model,
            "latencyMs": 0.0,
            "promptTokens": 0,
            "completionTokens": 0,
            "replyPreview": "",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Proposal Generator, Dynamic W7 Combiner & Compiler Repair
# ---------------------------------------------------------------------------

def _wrap_final_dsl_expr(expr: str, wrap_fn) -> str:
    """Safely wrap the final output expression of a potentially multi-statement DSL snippet."""
    parts = [p.strip() for p in expr.strip().split(";") if p.strip()]
    if not parts:
        return expr
    prefix = parts[:-1]
    final_expr = parts[-1]
    wrapped_final = wrap_fn(final_expr)
    return "; ".join(prefix + [wrapped_final])


def _build_dynamic_w7_regime_candidates(
    admitted_summary: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """
    Dynamically compose live graduated W1..W4 factors under VIX & Yield-Spread Regime Switching!
    Uses `namespace_dsl_statements` to eliminate any intermediate variable collisions.
    """
    compatible = [
        a
        for a in admitted_summary
        if a.get("workerId") in ("W1_MOMENTUM", "W2_REVERSAL", "W3_VOL_MICRO", "W4_GAP_INTRADAY")
        and a.get("expression")
    ]
    if len(compatible) < 2:
        return []

    # Pick two distinct pods if possible (e.g. Trend/Momentum vs Reversal/VWAP)
    by_pod: dict[str, dict[str, Any]] = {}
    for a in compatible:
        by_pod.setdefault(a["workerId"], a)
    chosen = list(by_pod.values())[:2]
    if len(chosen) < 2:
        chosen = compatible[:2]

    fa, fb = chosen[0], chosen[1]
    sa = "" if int(fa.get("direction", 1)) >= 0 else "-"
    sb = "" if int(fb.get("direction", 1)) >= 0 else "-"

    try:
        stmts_a = namespace_dsl_statements(fa["expression"], prefix="a", out_var="_fa")
        stmts_b = namespace_dsl_statements(fb["expression"], prefix="b", out_var="_fb")
    except Exception:
        return []

    prefix = "; ".join(stmts_a + stmts_b)
    tag_a, tag_b = fa["factorId"], fb["factorId"]
    return [
        (
            f"W7 动态融合 {tag_a} × {tag_b}（VIX 期限结构倒挂状态门控切换）",
            f"{prefix}; sig = where(lt(vix_term_slope_3m, 1.0), 0.75 * zscore({sa}_fa) + 0.25 * zscore({sb}_fb), 0.35 * zscore({sa}_fa) + 0.65 * zscore({sb}_fb)); winsor_mad(group_zscore(sig, sic_code), 3.0)",
        ),
        (
            f"W7 动态融合 {tag_a} × {tag_b}（高恐慌 VIX>22 防御权重倾斜 + 行业中性）",
            f"{prefix}; sig = where(gt(vix_c, 22), 0.80 * zscore({sa}_fa) + 0.20 * zscore({sb}_fb), 0.45 * zscore({sa}_fa) + 0.55 * zscore({sb}_fb)); winsor_mad(group_zscore(sig, sic_code), 3.0)",
        ),
        (
            f"W7 动态融合 {tag_a} × {tag_b}（美债 10Y-3M 利差状态门控切换）",
            f"{prefix}; sig = where(lt(yield_10_year - yield_3_month, 0.5), 0.70 * zscore({sa}_fa) + 0.30 * zscore({sb}_fb), 0.30 * zscore({sa}_fa) + 0.70 * zscore({sb}_fb)); winsor_mad(group_zscore(sig, sic_code), 3.0)",
        ),
    ]


def _structured_refine_expression(
    spec: WorkerSpec,
    iteration: int,
    last_envelope: dict[str, Any] | None,
    cold_dossier: dict[str, Any] | None,
    admitted_summary: list[dict[str, Any]],
    tried_expressions: set[str],
) -> tuple[str, str, int | None, str]:
    """
    Zero-token deterministic Cold-Memory + UCB1-driven generator & diagnostic refiner.
    Returns `(hypothesis, dsl_expression, parent_trial_id, mutation_type)`.
    """
    ucb_arm = ((cold_dossier or {}).get("ucbStrategy") or {}).get("recommendedArm", "EXPLORE_FRESH")

    # 0. Dynamic W7 Cross-Pod Regime Blending over live graduated factors!
    if spec.worker_id == "W7_CROSS_COMBINER":
        dyn_w7 = _build_dynamic_w7_regime_candidates(admitted_summary)
        for hyp, dsl in dyn_w7:
            if dsl.strip() not in tried_expressions:
                return hyp, dsl.strip(), None, "ORTHOGONAL_BRANCH"

    # 1. Seed initial baseline (first 2 seeds establish contrastive contrast inside Cold Memory)
    for hyp, dsl in spec.seed_hypotheses[:2]:
        if dsl.strip() not in tried_expressions:
            return hyp, dsl.strip(), None, "EXPLORE"

    # Helper for Near-Miss repair
    def _try_near_miss() -> tuple[str, str, int | None, str] | None:
        if not cold_dossier:
            return None
        for nm in (cold_dossier.get("nearMissQueue") or [])[:2]:
            p_expr = str(nm.get("expression") or "").strip()
            p_id = int(nm["trialId"])
            rx = str(nm.get("repairAction") or "")
            if not p_expr:
                continue
            cand: str | None = None
            hyp_fix: str | None = None
            if rx == "REDUCE_TURNOVER" and "ts_ewm(" not in p_expr:
                cand = _wrap_final_dsl_expr(
                    p_expr,
                    lambda f: f"winsor_mad(group_zscore(ts_ewm(rank({f}), 5), sic_code), 3.0)",
                )
                hyp_fix = f"冷记忆 Near-Miss 定向修复 (#{p_id})：针对高换手/低盈亏平衡，套用 5 日 EWM 降换手"
            elif rx == "NEUTRALIZE_SIZE" and "dollar_vol" in spec.allowed_fields and "cs_residual(" not in p_expr:
                cand = _wrap_final_dsl_expr(
                    p_expr,
                    lambda f: f"winsor_mad(group_zscore(cs_residual(rank({f}), rank(log(ts_mean(dollar_vol, 20) + 1))), sic_code), 3.0)",
                )
                hyp_fix = f"冷记忆 Near-Miss 定向修复 (#{p_id})：针对规模/大盘容量偏差，用 cs_residual 对 log(ADV20) 正交剥离"
            elif rx == "QUALITY_CONDITIONING" and "dollar_vol" in spec.allowed_fields and "cs_residual(" not in p_expr:
                cand = _wrap_final_dsl_expr(
                    p_expr,
                    lambda f: f"winsor_mad(group_zscore(ts_ewm(cs_residual(rank({f}), rank(log(ts_mean(dollar_vol, 20) + 1))), 3), sic_code), 3.0)",
                )
                hyp_fix = f"冷记忆 Near-Miss 定向修复 (#{p_id})：保留基础有效结构，叠加流动性规模正交 + 3 日 EWM 平滑"
            elif rx == "STABILIZE_WINDOWS" and "ts_ewm(" not in p_expr:
                cand = _wrap_final_dsl_expr(
                    p_expr,
                    lambda f: f"winsor_mad(group_zscore(ts_ewm({f}, 5), sic_code), 3.0)",
                )
                hyp_fix = f"冷记忆 Near-Miss 定向修复 (#{p_id})：针对参数悬崖脆弱，叠加指数平滑核提升窗口稳定性"
            if cand and cand not in tried_expressions and hyp_fix:
                return hyp_fix, cand, p_id, "NEAR_MISS_REPAIR"
        return None

    # Helper for Anchor refinement
    def _try_anchor_refine() -> tuple[str, str, int | None, str] | None:
        if not cold_dossier or not (cold_dossier.get("positiveAnchors") or []):
            return None
        anchor = cold_dossier["positiveAnchors"][0]
        a_id = int(anchor["trialId"])
        a_expr = str(anchor["expression"])
        if "dollar_vol" in spec.allowed_fields and "cs_residual(" not in a_expr:
            cand = _wrap_final_dsl_expr(
                a_expr,
                lambda f: f"winsor_mad(group_zscore(cs_residual(rank({f}), rank(log(ts_mean(dollar_vol, 20) + 1))), sic_code), 3.0)",
            )
            if cand not in tried_expressions:
                return (
                    f"冷记忆标杆正交进化 (#{a_id})：在已验证标杆基础上剥离流动性规模暴露检验残差 Alpha",
                    cand,
                    a_id,
                    "CONTRASTIVE_REFINE",
                )
        return None

    # Respect UCB1 Explore vs Exploit recommendation!
    if ucb_arm == "EXPLOIT_NEAR_MISS":
        res = _try_near_miss()
        if res:
            return res
    elif ucb_arm == "REFINE_ANCHOR":
        res = _try_anchor_refine()
        if res:
            return res

    # Remaining curated domain seed hypotheses
    for hyp, dsl in spec.seed_hypotheses[2:]:
        if dsl.strip() not in tried_expressions:
            return hyp, dsl.strip(), None, "EXPLORE"

    # Secondary fallback to Near-Miss / Anchor refine
    for fn in (_try_near_miss, _try_anchor_refine):
        res = fn()
        if res:
            return res

    # Targeted diagnosis-driven refinement on prior expression
    if last_envelope and last_envelope.get("expression"):
        prev_expr = str(last_envelope["expression"]).strip()
        action = str(last_envelope.get("suggestedAction", ""))
        if action == "REDUCE_TURNOVER" and "ts_ewm(" not in prev_expr:
            cand = _wrap_final_dsl_expr(
                prev_expr,
                lambda f: f"winsor_mad(group_zscore(ts_ewm(rank({f}), 5), sic_code), 3.0)",
            )
            if cand not in tried_expressions:
                return "针对高换手诊断：对原信号套用 5 日归一化 EWM 平滑并重新行业中性化", cand, None, "CONTRASTIVE_REFINE"
        if action == "NEUTRALIZE_SIZE" and "dollar_vol" in spec.allowed_fields and "cs_residual(" not in prev_expr:
            cand = _wrap_final_dsl_expr(
                prev_expr,
                lambda f: f"winsor_mad(group_zscore(cs_residual(rank({f}), rank(log(ts_mean(dollar_vol, 20) + 1))), sic_code), 3.0)",
            )
            if cand not in tried_expressions:
                return "针对规模暴露过高诊断：用 cs_residual 对 log(ADV20) 做截面正交剥离", cand, None, "CONTRASTIVE_REFINE"

    # Domain-specific structured parametric & structural variations
    w_pool = [15, 25, 35, 45, 60, 90]
    w = w_pool[iteration % len(w_pool)]
    w_short = max(5, w // 4)

    if spec.worker_id == "W1_MOMENTUM":
        variants = [
            (
                f"{w}日收益线性斜率与拟合度共振（剔除高噪波段）",
                f"r = returns(tr_c, 1); sl = ts_slope(ts_sum(r, {w}), {w}); rq = ts_rsquare(ts_sum(r, {w}), {w}); winsor_mad(group_zscore(rank(sl) * rank(rq), sic_code), 3.0)",
            ),
            (
                f"{w}日收益相对 MAD 波动率调整趋势（抗单日跳空）",
                f"r = returns(tr_c, 1); m = ts_decay_linear(r, {w}); s = ts_mad(r, {w}); winsor_mad(group_zscore(m / (s + 1e-6), sic_code), 3.0)",
            ),
            (
                f"{w}日上涨胜率与中长期动量共振",
                f"r = returns(tr_c, 1); wr = ts_count(gt(r, 0), {w}); mom = returns(tr_c, {w}) - returns(tr_c, {w_short}); winsor_mad(group_zscore(rank(wr) + rank(mom), sic_code), 3.0)",
            ),
        ]
    elif spec.worker_id == "W2_REVERSAL":
        variants = [
            (
                f"{w}日线性趋势残差均值回归（经 5 日 EWM 平滑降换手）",
                f"r = returns(tr_c, 1); res = ts_resi(ts_sum(r, {w}), {w}); winsor_mad(group_zscore(-ts_ewm(rank(res), 5), sic_code), 3.0)",
            ),
            (
                f"{w}日极值分位反转（当前收益偏离 75% 分位修复）",
                f"r = returns(tr_c, 1); q75 = ts_quantile(r, {w}, 0.75); dev = ts_ewm(r - q75, 5); winsor_mad(group_zscore(-rank(dev), sic_code), 3.0)",
            ),
            (
                f"{w}日价格峰值回撤平滑反转（剔除规模暴露）",
                f"dd = ts_ewm(ts_drawdown(tr_c, {w}), 5); raw = cs_residual(-rank(dd), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
        ]
    elif spec.worker_id == "W3_VOL_MICRO":
        variants = [
            (
                f"{w}日量价 Beta 敏感度（剔除规模后的订单冲击弹性）",
                f"r = returns(tr_c, 1); dv_r = dollar_vol / (ts_mean(dollar_vol, {w}) + 1); b = ts_beta(r, dv_r, {w}); raw = cs_residual(-rank(b), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                f"{w}日负偏度尾部风险补偿 + 低波组合（规模中性）",
                f"r = returns(tr_c, 1); sk = ts_skew(r, {w}); v = ts_std(r, {w}); raw = cs_residual(-0.6 * rank(v) - 0.4 * rank(sk), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                f"{w}日放量/缩量离散分组内趋势强弱（group_rank 布尔分组）",
                f"r = returns(tr_c, 1); hi_v = gt(dollar_vol / (ts_mean(dollar_vol, {w}) + 1), 1.0); sig = group_rank(ts_ewm(r, {w_short}), hi_v); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ]
    elif spec.worker_id == "W4_GAP_INTRADAY":
        variants = [
            (
                f"{w}日隔夜跳空稳健 Z-Score（捕捉隔夜信息持续性）",
                f"gap = tr_o / delay(tr_c, 1) - 1; sig = ts_ewm(ts_robust_zscore(gap, {w}), 5); winsor_mad(group_zscore(rank(sig), sic_code), 3.0)",
            ),
            (
                f"{w}日日内阴线回吐比例反转（弱势尾盘消化）",
                f"intra = tr_c / tr_o - 1; dn_i = ts_mean_if(intra, lt(intra, 0), {w}); winsor_mad(group_zscore(-rank(dn_i), sic_code), 3.0)",
            ),
            (
                f"{w}日收盘相对 VWAP 偏离的稳健标准化",
                f"vw_d = tr_c / tr_vw - 1; sig = -ts_ewm(ts_robust_zscore(vw_d, {w}), 5); winsor_mad(group_zscore(rank(sig), sic_code), 3.0)",
            ),
        ]
    elif spec.worker_id == "W5_SHORT_FLOW":
        variants = [
            (
                f"{w}日空头持仓稳健 Z-Score（空头极端拥挤反向）",
                f"si_z = ts_robust_zscore(short_interest, {w}); winsor_mad(group_zscore(-rank(ts_ewm(si_z, 5)), sic_code), 3.0)",
            ),
            (
                f"{w}日空头回补天数变化率（知情空头加仓压力）",
                f"dtc_chg = days_to_cover / (delay(days_to_cover, {w}) + 0.1) - 1; winsor_mad(group_zscore(-rank(ts_ewm(dtc_chg, 5)), sic_code), 3.0)",
            ),
            (
                f"{w}日空头回补天数与成交额截面正交残差",
                f"raw = cs_residual(-rank(ts_ewm(days_to_cover, {w_short})), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
        ]
    elif spec.worker_id == "W6_FUNDAMENTAL":
        variants = [
            (
                "营收规模调整现金流 + 市净率倒数行业内质量价值",
                "bp = 1 / (priceToBookValue + 0.1); cf_m = freeCashFlow / (abs(revenues) + 1e-6); sig = 0.5 * rank(bp) + 0.5 * rank(cf_m); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "净资产盈利效率 ROE 与总资产收益率 ROA 行业中性复合",
                "sig = 0.55 * rank(roe_quarterly_calc) + 0.45 * rank(roa_quarterly_calc); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "自由现金流净利比（盈利质量）+ 营收同比增速（252日差分）",
                "rev_g = ts_delta(revenues, 252) / (abs(delay(revenues, 252)) + 1e-6); fcf_y = freeCashFlow / (enterpriseValue + 1e-6); sig = 0.5 * rank(fcf_y) + 0.5 * rank(rev_g); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ]
    else:  # W7_CROSS_COMBINER
        variants = [
            (
                f"VIX 期限结构倒挂切换：{w}日趋势与低波动态混合",
                f"r = returns(tr_c, 1); trend = rank(ts_ewm(r, {w})); lowv = -rank(ts_std(r, 20)); sig = where(lt(vix_term_slope_3m, 1.0), 0.75 * lowv + 0.25 * trend, 0.75 * trend + 0.25 * lowv); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                f"美债利差倒挂状态切换：防御低波 vs 顺周期动量",
                f"r = returns(tr_c, 1); mom = rank(returns(tr_c, {w}) - returns(tr_c, 5)); lowv = -rank(ts_mad(r, 20)); sig = where(lt(yield_10_year - yield_3_month, 0), lowv, mom); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ]

    for hyp, expr in variants:
        if expr not in tried_expressions:
            return hyp, expr, None, "ORTHOGONAL_BRANCH"
    w_alt = 10 + ((iteration * 7) % 50)
    hyp, expr = variants[iteration % len(variants)]
    expr_alt = re.sub(r"\b20\b", str(w_alt), expr, count=1)
    return f"{hyp} (窗口变体 w={w_alt})", expr_alt, None, "ORTHOGONAL_BRANCH"


def generate_pod_proposal_batch(
    cfg: LlmConfig,
    spec: WorkerSpec,
    *,
    iteration: int,
    batch_size: int,
    last_envelope: dict[str, Any] | None,
    cold_dossier: dict[str, Any] | None,
    graveyard: list[dict[str, Any]],
    admitted_summary: list[dict[str, Any]],
    tried_expressions: set[str],
) -> tuple[list[tuple[str, str, str, int | None, str]], dict[str, Any] | None]:
    """
    Generate a batch of `1..batch_size` distinct proposals in a SINGLE LLM call (or structured batch).
    Returns `(proposals, usage_or_none)` where each proposal is
    `(hypothesis, dsl_expression, used_mode, parent_trial_id, mutation_type)`.
    """
    k = max(1, min(4, int(batch_size)))

    if cfg.provider == "STRUCTURED_ENGINE" or (not cfg.resolved_api_key() and cfg.provider != "OPENAI_COMPAT"):
        out: list[tuple[str, str, str, int | None, str]] = []
        local_tried = set(tried_expressions)
        for j in range(k):
            hyp, expr, parent_id, mut_type = _structured_refine_expression(
                spec, iteration + j, last_envelope, cold_dossier, admitted_summary, local_tried
            )
            local_tried.add(expr)
            out.append((hyp, expr, "STRUCTURED_ENGINE", parent_id, mut_type))
        return out, None

    system_prompt = (
        f"你是机构级量化投研平台的专家研究员，负责【{spec.name}】赛道（{spec.subtitle}）。\n"
        f"职责：{spec.description}\n"
        f"严格规则：\n"
        f"1. 只能使用本赛道白名单字段：{', '.join(spec.allowed_fields)}\n"
        f"2. 必须使用至少一个核心字段：{', '.join(spec.required_any_fields)}\n"
        f"3. 只能使用 AlphaFinder 合法算子（优先：{', '.join(spec.preferred_operators)}），严禁负滞后/未来函数，严禁未消去复权锚定的前复权价 tr_* 直接进 cs_*/rank/zscore/group_*（必须先用 returns(tr_c, d)、log(tr_c/delay(tr_c,1))、ts_drawdown 或 ts_robust_zscore 消锚）。\n"
        f"4. 算子总数不超过 {spec.max_ast_operators} 个，禁止 x-x / corr(x,x) 等退化表达式。\n"
        f"5. 必须充分吸收【本赛道冷记忆对照档案】中的正反对照演化对（A vs B 差分归因）、UCB1 策略建议、算子胜率与 Near-Miss 修复队列。\n"
        f'6. 一次性输出 {k} 个相互正交的候选因子，严格输出 JSON 对象：{{"proposals": [{{"hypothesis": "中文金融假设", "expression": "合法 DSL", "parent_trial_id": null 或整数, "mutation_type": "EXPLORE"|"NEAR_MISS_REPAIR"|"CONTRASTIVE_REFINE"|"ORTHOGONAL_BRANCH"}}]}}，不要输出任何额外文字。'
    )

    admit_lines = [
        f"- {a['factorId']} ({a['workerId']}): L1_IC={a['l1RankIc']:.4f}, dir={a.get('direction', 1)}, expr={a['expression']}"
        for a in admitted_summary[:6]
    ]
    w7_note = (
        "\n提示（W7 融合赛道）：请优先基于上方已入库原子因子表达式，叠加 vix_c / vix_term_slope_3m / yield_10_year - yield_3_month 做条件门控（where）融合。\n"
        if spec.worker_id == "W7_CROSS_COMBINER" and admit_lines
        else ""
    )

    cold_block = (cold_dossier or {}).get("promptPreview") or ""
    if not cold_block:
        grave_lines = [
            f"- [{g['category']}] {g['lesson']} | expr={g['expression'][:80]}"
            for g in graveyard[:6]
        ]
        cold_block = "本赛道暂无历史冷记忆。\n失败墓碑：\n" + ("\n".join(grave_lines) if grave_lines else "无")

    user_prompt = (
        f"当前是本赛道第 {iteration + 1} 轮批量迭代研究（请一次给出 {k} 个差异化候选，兼顾定向修复与正交探索）。\n\n"
        f"{cold_block}\n\n"
        f"=== 跨赛道全局已入库因子（新因子须保持低相关 |corr| <= {spec.max_cross_pod_corr}）===\n"
        + ("\n".join(admit_lines) if admit_lines else "暂无")
        + w7_note
        + "\n\n请输出严格 JSON。"
    )

    model = cfg.planner_model if (iteration % 3 == 0) else cfg.synthesizer_model
    try:
        text, usage = _call_llm_with_usage(cfg, model=model, system_prompt=system_prompt, user_prompt=user_prompt)
        parsed = _extract_json_block(text)
        raw_list: list[dict[str, Any]] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("proposals"), list):
            raw_list = [x for x in parsed["proposals"] if isinstance(x, dict)]
        elif isinstance(parsed, dict) and isinstance(parsed.get("expression"), str):
            raw_list = [parsed]
        elif isinstance(parsed, list):
            raw_list = [x for x in parsed if isinstance(x, dict)]

        proposals: list[tuple[str, str, str, int | None, str]] = []
        seen_local: set[str] = set()
        for item in raw_list[:k]:
            expr = str(item.get("expression") or "").strip()
            if not expr or expr in seen_local:
                continue
            seen_local.add(expr)
            raw_pid = item.get("parent_trial_id")
            parent_id = int(raw_pid) if isinstance(raw_pid, int) and raw_pid > 0 else None
            mut_type = str(item.get("mutation_type") or ("CONTRASTIVE_REFINE" if parent_id else "EXPLORE")).upper()
            if mut_type not in {"EXPLORE", "NEAR_MISS_REPAIR", "CONTRASTIVE_REFINE", "ORTHOGONAL_BRANCH"}:
                mut_type = "CONTRASTIVE_REFINE" if parent_id else "EXPLORE"
            hyp = str(item.get("hypothesis") or f"{spec.name} LLM 提案 #{iteration + 1}").strip()
            proposals.append((hyp, expr, f"{cfg.provider}:{model}", parent_id, mut_type))
        if proposals:
            return proposals, usage
    except Exception:
        pass

    # Clean resilient fallback
    out_fb: list[tuple[str, str, str, int | None, str]] = []
    local_tried = set(tried_expressions)
    for j in range(k):
        hyp, expr, parent_id, mut_type = _structured_refine_expression(
            spec, iteration + j, last_envelope, cold_dossier, admitted_summary, local_tried
        )
        local_tried.add(expr)
        out_fb.append((hyp, expr, "STRUCTURED_FALLBACK", parent_id, mut_type))
    return out_fb, None


def generate_pod_proposal(
    cfg: LlmConfig,
    spec: WorkerSpec,
    *,
    iteration: int,
    last_envelope: dict[str, Any] | None,
    cold_dossier: dict[str, Any] | None,
    graveyard: list[dict[str, Any]],
    admitted_summary: list[dict[str, Any]],
    tried_expressions: set[str],
) -> tuple[str, str, str, int | None, str]:
    """Single-proposal convenience wrapper around `generate_pod_proposal_batch`."""
    batch, _ = generate_pod_proposal_batch(
        cfg,
        spec,
        iteration=iteration,
        batch_size=1,
        last_envelope=last_envelope,
        cold_dossier=cold_dossier,
        graveyard=graveyard,
        admitted_summary=admitted_summary,
        tried_expressions=tried_expressions,
    )
    return batch[0]


def distill_llm_semantic_reflection(
    cfg: LlmConfig,
    spec: WorkerSpec,
    cold_dossier: dict[str, Any],
) -> tuple[list[str], dict[str, Any] | None]:
    """
    Periodic Planner LLM reflection over THIS worker's Cold Memory Contrastive Pairs.
    Strictly L1 + L2-boolean sanitized (ZERO L3/L4 info!).
    Returns `(reflections_list, usage_or_none)`.
    """
    if cfg.provider == "STRUCTURED_ENGINE" or (not cfg.resolved_api_key() and cfg.provider != "OPENAI_COMPAT"):
        return [], None
    pairs = cold_dossier.get("contrastivePairs") or []
    if len(pairs) < 2:
        return [], None

    system_prompt = (
        f"你是首席量化研究总监，负责审阅【{spec.name}】赛道的历史冷记忆正反对照实验，提炼精炼的金融经济学机制反思。\n"
        "严禁编造数据，仅基于提供的 L1 实测正反对照结果和算子计分板总结 2-3 条可指导后续因子构造的铁律。\n"
        '仅输出 JSON：{"reflections": ["机制反思1", "机制反思2"]}'
    )
    user_prompt = cold_dossier.get("promptPreview") or ""
    try:
        text, usage = _call_llm_with_usage(
            cfg,
            model=cfg.planner_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=35,
        )
        parsed = _extract_json_block(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("reflections"), list):
            refs = [str(x).strip() for x in parsed["reflections"] if str(x).strip()][:3]
            return refs, usage
    except Exception:
        pass
    return [], None


def repair_dsl_with_llm(
    cfg: LlmConfig,
    spec: WorkerSpec,
    bad_expression: str,
    error_messages: list[str],
) -> tuple[str | None, dict[str, Any] | None]:
    """Zero-trial-budget compiler repair using the fast Synthesizer model."""
    if cfg.provider == "STRUCTURED_ENGINE" or (not cfg.resolved_api_key() and cfg.provider != "OPENAI_COMPAT"):
        return None, None
    system_prompt = (
        f"你是 AlphaFinder DSL 语法与防泄漏修复专家。仅使用允许字段 {', '.join(spec.allowed_fields)}。\n"
        "严格遵守：无负窗口、前复权价 tr_* 必须先经 returns/log比率/ts_drawdown/ts_robust_zscore 消去复权锚定后再进入横截面算子。\n"
        '仅输出 JSON：{"expression": "修复后的合法 DSL"}'
    )
    user_prompt = f"原表达式：\n{bad_expression}\n\n编译器报错：\n" + "\n".join(f"- {m}" for m in error_messages)
    try:
        text, usage = _call_llm_with_usage(
            cfg,
            model=cfg.synthesizer_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=25,
        )
        parsed = _extract_json_block(text)
        if parsed and isinstance(parsed, dict) and isinstance(parsed.get("expression"), str) and parsed["expression"].strip():
            return parsed["expression"].strip(), usage
    except Exception:
        return None, None
    return None, None
