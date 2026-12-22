"""
Safe strongly-typed Factor DSL Compiler & Restricted Account Risk DSL Interpreter.

Zero Python `eval`. Enforces 4 Institutional Anti-Leakage Static Gates + Degeneracy Guard:
1. Whitelist & Static Snapshot Table Firewall + Degenerate Subexpression Rejection
2. Strict Causal Positive Window / Delay (d in [1, 504])
3. Two-Sorted Adjustment-Anchor Type System (arXiv:2611.07751)
4. Category / Discrete Group Isolation, Field Clock Propagation & Coverage Bounds

Absorbs full v2 & Qlib-compatible operator suite (60+ operators).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Literal

from alphafinder.data.catalog import (
    BLOCKED_STATIC_FIELD_MAP,
    FIELD_REGISTRY_MAP,
    FieldClock,
    FieldSpec,
    SortType,
)

MAX_EXPRESSION_LENGTH = 4000
MAX_EXPRESSION_NODES = 1000

CLOCK_ORDER: dict[FieldClock, int] = {
    "PRE_OPEN_T": 0,
    "OPEN_T": 1,
    "CLOSE_T": 2,
}


def max_clock(a: FieldClock, b: FieldClock) -> FieldClock:
    return a if CLOCK_ORDER[a] >= CLOCK_ORDER[b] else b


def is_anchor_sensitive(s: SortType) -> bool:
    return s in {"AdjPrice", "LogAdjPrice", "AdjVolume"}


@dataclass(frozen=True)
class Span:
    line: int
    col: int
    length: int


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int
    length: int


@dataclass
class Diagnostic:
    severity: Literal["error", "warning", "info"]
    gate: str
    code: str
    message: str
    line: int
    col: int
    length: int
    suggestion: str | None = None

    def to_api_dict(self) -> dict:
        d = {
            "severity": self.severity,
            "gate": self.gate,
            "code": self.code,
            "message": self.message,
            "line": self.line,
            "col": self.col,
            "length": self.length,
        }
        if self.suggestion:
            d["suggestion"] = self.suggestion
        return d


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NumExpr:
    value: float
    span: Span


@dataclass(frozen=True)
class IdentExpr:
    name: str
    span: Span


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    arg: Any
    span: Span


@dataclass(frozen=True)
class BinaryExpr:
    op: str
    left: Any
    right: Any
    span: Span


@dataclass(frozen=True)
class TernaryExpr:
    cond: Any
    then_br: Any
    else_br: Any
    span: Span


@dataclass(frozen=True)
class CallExpr:
    fn: str
    args: tuple[Any, ...]
    span: Span


@dataclass(frozen=True)
class Stmt:
    target: str | None
    expr: Any
    span: Span


# ---------------------------------------------------------------------------
# Operator Registry (60+ Operators: Core + V2 + Qlib-Compatible)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpDef:
    stage: Literal["EL", "TS", "CS", "GROUP"]
    min_arity: int
    max_arity: int
    anchor_behavior: Literal[
        "PRESERVE",
        "PRESERVE_SECOND",
        "CANCEL_TO_INVARIANT",
        "LOG_SHIFT",
        "REQUIRE_INVARIANT",
        "PAIRWISE_CORR",
        "BOOL_OUT",
    ]
    description: str
    window_arg_index: int | None = None
    min_window: int = 1
    group_arg_index: int | None = None
    scalar_arg_index: int | None = None
    scalar_bounds: tuple[float, float] | None = None


OPERATOR_REGISTRY: dict[str, OpDef] = {
    # Elementwise & Branching
    "abs": OpDef("EL", 1, 1, "PRESERVE", "绝对值"),
    "sign": OpDef("EL", 1, 1, "CANCEL_TO_INVARIANT", "符号函数 (-1/0/1)"),
    "log": OpDef("EL", 1, 1, "LOG_SHIFT", "自然对数（AdjPrice 转为可加偏移 LogAdjPrice）"),
    "sqrt": OpDef("EL", 1, 1, "REQUIRE_INVARIANT", "平方根"),
    "clip": OpDef("EL", 3, 3, "REQUIRE_INVARIANT", "截断 clip(x, lo, hi)"),
    "max": OpDef("EL", 2, 2, "PRESERVE", "两值取大"),
    "min": OpDef("EL", 2, 2, "PRESERVE", "两值取小"),
    "maximum": OpDef("EL", 2, 2, "PRESERVE", "逐元素较大值（max 别名）"),
    "minimum": OpDef("EL", 2, 2, "PRESERVE", "逐元素较小值（min 别名）"),
    "gt": OpDef("EL", 2, 2, "BOOL_OUT", "逐元素比较 x > y，输出 0/1"),
    "lt": OpDef("EL", 2, 2, "BOOL_OUT", "逐元素比较 x < y，输出 0/1"),
    "if_else": OpDef("EL", 3, 3, "PRESERVE_SECOND", "条件分支 if_else(cond, a, b)"),
    "where": OpDef("EL", 3, 3, "PRESERVE_SECOND", "空值安全条件分支 where(cond, a, b)；cond 缺失返回 null"),
    "fillna": OpDef("EL", 2, 2, "REQUIRE_INVARIANT", "常量填充缺失值"),
    # Time-Series Basic & Convenience (strictly causal per entity_id)
    "ts_delay": OpDef("TS", 2, 2, "PRESERVE", "滞后 d 个交易日", window_arg_index=1),
    "delay": OpDef("TS", 2, 2, "PRESERVE", "滞后 d 个交易日（ts_delay 别名）", window_arg_index=1),
    "ts_delta": OpDef("TS", 2, 2, "PRESERVE", "差分 x[t] - x[t-d]（LogAdjPrice 差分消锚）", window_arg_index=1),
    "ts_pct_change": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "百分比变化 x[t]/x[t-d]-1（消去复权锚定）", window_arg_index=1),
    "returns": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "区间收益率 x/delay(x,w)-1（消去复权锚定）", window_arg_index=1),
    "ts_mean": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日滚动均值", window_arg_index=1),
    "ts_sum": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日滚动求和", window_arg_index=1),
    "ts_std": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日滚动标准差（一阶齐次）", window_arg_index=1, min_window=2),
    "ts_min": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日滚动最小值", window_arg_index=1),
    "ts_max": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日滚动最大值", window_arg_index=1),
    "ts_ema": OpDef("TS", 2, 2, "PRESERVE", "指数移动平均（递归 EMA）", window_arg_index=1),
    "ts_ewm": OpDef("TS", 2, 2, "PRESERVE", "有限 w 日归一化指数加权均值（V2，无无限递归历史）", window_arg_index=1),
    "ts_wma": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日线性加权平均", window_arg_index=1),
    "ts_decay_linear": OpDef("TS", 2, 2, "PRESERVE", "完整 w 日按 1..w 线性衰减加权均值（V2 严格满窗）", window_arg_index=1),
    # Time-Series Robust, Conditional & Position/Streak V2 Operators
    "ts_median": OpDef("TS", 2, 2, "PRESERVE", "完整 w 日窗口中位数（V2）", window_arg_index=1),
    "ts_mad": OpDef("TS", 2, 2, "PRESERVE", "窗口内 median(|x - median(x)|) 绝对中位差（V2）", window_arg_index=1, min_window=2),
    "ts_quantile": OpDef("TS", 3, 3, "PRESERVE", "过去 w 日滚动 q 分位数 ts_quantile(x, w, q)", window_arg_index=1, scalar_arg_index=2, scalar_bounds=(0.0, 1.0)),
    "ts_rank": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "时序分位排名（消去复权锚定）", window_arg_index=1, min_window=2),
    "ts_zscore": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "时序标准化 (x-mean)/std（消去复权锚定）", window_arg_index=1, min_window=2),
    "ts_robust_zscore": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "稳健时序标准化 (x-median)/(1.4826*MAD)（V2 抗极值）", window_arg_index=1, min_window=2),
    "ts_drawdown": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "当前正价相对过去 w 日峰值回撤 x/max_w(x)-1（V2 消锚）", window_arg_index=1, min_window=2),
    "ts_count": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "完整 w 日窗口内条件非零次数（V2，缺失非 false）", window_arg_index=1),
    "ts_mean_if": OpDef("TS", 3, 3, "PRESERVE", "条件滚动均值 ts_mean_if(x, cond, w)（V2）", window_arg_index=2),
    "ts_bars_since": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "距最近条件非零交易日数，今日为 0（V2）", window_arg_index=1),
    "ts_streak": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "截至今日连续非零天数，最大 w（V2）", window_arg_index=1),
    "ts_arg_max": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日最大值位置 1..w（精确滑窗）", window_arg_index=1, min_window=2),
    "ts_arg_min": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日最小值位置 1..w（精确滑窗）", window_arg_index=1, min_window=2),
    "ts_argmax": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日最大值首次出现位置 1..w（Qlib 兼容）", window_arg_index=1, min_window=2),
    "ts_argmin": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日最小值首次出现位置 1..w（Qlib 兼容）", window_arg_index=1, min_window=2),
    "ts_skew": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日滚动偏度（尺度不变）", window_arg_index=1, min_window=3),
    # Time-Series Regression & Pairwise Correlation (Qlib + V2 Centered OLS)
    "ts_slope": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日线性时间趋势斜率（Qlib 兼容）", window_arg_index=1, min_window=2),
    "ts_rsquare": OpDef("TS", 2, 2, "CANCEL_TO_INVARIANT", "过去 w 日线性趋势拟合优度 R²（尺度不变）", window_arg_index=1, min_window=2),
    "ts_resi": OpDef("TS", 2, 2, "PRESERVE", "过去 w 日线性时间趋势当前残差（Qlib 兼容）", window_arg_index=1, min_window=2),
    "ts_corr": OpDef("TS", 3, 3, "PAIRWISE_CORR", "过去 w 日滚动相关系数（尺度不变）", window_arg_index=2, min_window=2),
    "ts_corr_v2": OpDef("TS", 3, 3, "PAIRWISE_CORR", "中心化数值稳定 Pearson 相关（V2 满配对窗，零方差返回 null）", window_arg_index=2, min_window=2),
    "ts_cov": OpDef("TS", 3, 3, "REQUIRE_INVARIANT", "过去 w 日滚动协方差", window_arg_index=2, min_window=2),
    "ts_beta": OpDef("TS", 3, 3, "REQUIRE_INVARIANT", "滚动 OLS 斜率 ts_beta(y, x, w)（V2 中心化满配对窗）", window_arg_index=2, min_window=2),
    "ts_residual": OpDef("TS", 3, 3, "REQUIRE_INVARIANT", "滚动含截距 OLS 当前残差 ts_residual(y, x, w)（V2）", window_arg_index=2, min_window=2),
    # Cross-Sectional (STRICTLY inside PIT universe_mask, partition_by=date)
    "cs_rank": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内横截面百分位排名 [0, 1]"),
    "rank": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内横截面排名（cs_rank 别名）"),
    "cs_zscore": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内横截面 Z-Score"),
    "zscore": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内横截面 Z-Score（cs_zscore 别名）"),
    "cs_demean": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内横截面去均值"),
    "cs_winsorize": OpDef("CS", 1, 2, "REQUIRE_INVARIANT", "当日 PIT 池内 MAD 去极值（默认 3x）"),
    "winsor": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内 2.5σ 截尾去极值"),
    "winsor_mad": OpDef("CS", 2, 2, "REQUIRE_INVARIANT", "当日 PIT 池内 threshold×MAD 截尾", scalar_arg_index=1, scalar_bounds=(0.01, 20.0)),
    "cs_scale": OpDef("CS", 1, 1, "REQUIRE_INVARIANT", "当日 PIT 池内 L1 归一使 sum(|x|)=1"),
    "cs_residual": OpDef("CS", 2, 2, "REQUIRE_INVARIANT", "逐日 PIT 池内含截距截面 OLS 残差 cs_residual(y, x)（V2）"),
    # Group Cross-Sectional (supports Category columns like sic_code AND discrete Bool expressions!)
    "group_neutralize": OpDef("GROUP", 2, 2, "REQUIRE_INVARIANT", "当日组内去均值中性化（支持 sic_code 或布尔分组）", group_arg_index=1),
    "group_rank": OpDef("GROUP", 2, 2, "REQUIRE_INVARIANT", "当日组内百分位排名（支持 sic_code 或布尔分组）", group_arg_index=1),
    "group_zscore": OpDef("GROUP", 2, 2, "REQUIRE_INVARIANT", "当日组内 Z-Score（支持 sic_code 或布尔分组）", group_arg_index=1),
}


# ---------------------------------------------------------------------------
# Lexer & Recursive Descent Parser
# ---------------------------------------------------------------------------

def tokenize(source: str) -> tuple[list[Token], list[Diagnostic]]:
    tokens: list[Token] = []
    errors: list[Diagnostic] = []
    i = 0
    line = 1
    col = 1
    n = len(source)

    while i < n:
        ch = source[i]
        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch == "#" or (ch == "/" and i + 1 < n and source[i + 1] == "/"):
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_col = col
            buf = []
            while i < n and (source[i].isdigit() or source[i] == "."):
                buf.append(source[i])
                i += 1
                col += 1
            if i < n and source[i] in ("e", "E"):
                buf.append(source[i])
                i += 1
                col += 1
                if i < n and source[i] in ("+", "-"):
                    buf.append(source[i])
                    i += 1
                    col += 1
                while i < n and source[i].isdigit():
                    buf.append(source[i])
                    i += 1
                    col += 1
            val = "".join(buf)
            tokens.append(Token("NUMBER", val, line, start_col, len(val)))
            continue
        if ch.isalpha() or ch == "_":
            start_col = col
            buf = []
            while i < n and (source[i].isalnum() or source[i] == "_"):
                buf.append(source[i])
                i += 1
                col += 1
            val = "".join(buf)
            tokens.append(Token("IDENT", val, line, start_col, len(val)))
            continue

        two = source[i : i + 2]
        if two in (">=", "<=", "==", "!=", "&&", "||"):
            tokens.append(Token("OP", two, line, col, 2))
            i += 2
            col += 2
            continue

        single_map = {
            "(": "LPAREN",
            ")": "RPAREN",
            ",": "COMMA",
            ";": "SEMI",
            "?": "QMARK",
            ":": "COLON",
            "=": "EQ",
        }
        if ch in single_map:
            tokens.append(Token(single_map[ch], ch, line, col, 1))
            i += 1
            col += 1
            continue
        if ch in ("+", "-", "*", "/", ">", "<", "!"):
            tokens.append(Token("OP", ch, line, col, 1))
            i += 1
            col += 1
            continue

        errors.append(
            Diagnostic(
                severity="error",
                gate="SYNTAX",
                code="ILLEGAL_CHAR",
                message=f"非法字符 '{ch}'：受限 DSL 禁止任意 Python 语法、属性访问、引号或下标切片",
                line=line,
                col=col,
                length=1,
                suggestion="仅允许使用白名单字段、算子、数值常量与四则/比较运算符",
            )
        )
        i += 1
        col += 1

    tokens.append(Token("EOF", "", line, col, 1))
    return tokens, errors


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.errors: list[Diagnostic] = []
        self.node_count = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def consume(self) -> Token:
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def parse_program(self) -> list[Stmt]:
        stmts: list[Stmt] = []
        while self.peek().kind != "EOF":
            if self.peek().kind == "SEMI":
                self.consume()
                continue
            cur = self.peek()
            if cur.kind == "IDENT" and self.peek(1).kind == "EQ":
                name_tok = self.consume()
                self.consume()
                expr = self.parse_ternary()
                stmts.append(
                    Stmt(name_tok.value, expr, Span(name_tok.line, name_tok.col, name_tok.length))
                )
            else:
                expr = self.parse_ternary()
                stmts.append(Stmt(None, expr, expr.span))

            if self.peek().kind == "SEMI":
                self.consume()
            elif self.peek().kind != "EOF":
                unexp = self.peek()
                self.errors.append(
                    Diagnostic(
                        "error",
                        "SYNTAX",
                        "EXPECTED_SEMICOLON",
                        f"在 '{unexp.value}' 前缺少分号 ';' 或运算符",
                        unexp.line,
                        unexp.col,
                        unexp.length,
                        "多行表达式中，中间变量赋值语句须以分号 ; 结尾",
                    )
                )
                break
        return stmts

    def parse_ternary(self) -> Any:
        cond = self.parse_logic_or()
        if self.peek().kind == "QMARK":
            self.consume()
            then_br = self.parse_ternary()
            if self.peek().kind != "COLON":
                t = self.peek()
                self.errors.append(
                    Diagnostic("error", "SYNTAX", "EXPECTED_COLON", "三元表达式缺少 ':' 分隔符", t.line, t.col, t.length)
                )
                return then_br
            self.consume()
            else_br = self.parse_ternary()
            self.node_count += 1
            return TernaryExpr(cond, then_br, else_br, cond.span)
        return cond

    def parse_logic_or(self) -> Any:
        left = self.parse_logic_and()
        while self.peek().kind == "OP" and self.peek().value == "||":
            op = self.consume()
            right = self.parse_logic_and()
            self.node_count += 1
            left = BinaryExpr(op.value, left, right, Span(op.line, op.col, op.length))
        return left

    def parse_logic_and(self) -> Any:
        left = self.parse_comparison()
        while self.peek().kind == "OP" and self.peek().value == "&&":
            op = self.consume()
            right = self.parse_comparison()
            self.node_count += 1
            left = BinaryExpr(op.value, left, right, Span(op.line, op.col, op.length))
        return left

    def parse_comparison(self) -> Any:
        left = self.parse_additive()
        while self.peek().kind == "OP" and self.peek().value in (">", "<", ">=", "<=", "==", "!="):
            op = self.consume()
            right = self.parse_additive()
            self.node_count += 1
            left = BinaryExpr(op.value, left, right, Span(op.line, op.col, op.length))
        return left

    def parse_additive(self) -> Any:
        left = self.parse_multiplicative()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.consume()
            right = self.parse_multiplicative()
            self.node_count += 1
            left = BinaryExpr(op.value, left, right, Span(op.line, op.col, op.length))
        return left

    def parse_multiplicative(self) -> Any:
        left = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/"):
            op = self.consume()
            right = self.parse_unary()
            self.node_count += 1
            left = BinaryExpr(op.value, left, right, Span(op.line, op.col, op.length))
        return left

    def parse_unary(self) -> Any:
        if self.peek().kind == "OP" and self.peek().value in ("-", "!"):
            op = self.consume()
            arg = self.parse_unary()
            self.node_count += 1
            return UnaryExpr(op.value, arg, Span(op.line, op.col, op.length))
        if self.peek().kind == "OP" and self.peek().value == "+":
            self.consume()
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok.kind == "NUMBER":
            self.consume()
            self.node_count += 1
            return NumExpr(float(tok.value), Span(tok.line, tok.col, tok.length))
        if tok.kind == "IDENT":
            self.consume()
            self.node_count += 1
            if self.peek().kind == "LPAREN":
                self.consume()
                args: list[Any] = []
                if self.peek().kind != "RPAREN":
                    args.append(self.parse_ternary())
                    while self.peek().kind == "COMMA":
                        self.consume()
                        args.append(self.parse_ternary())
                if self.peek().kind != "RPAREN":
                    cur = self.peek()
                    self.errors.append(
                        Diagnostic(
                            "error",
                            "SYNTAX",
                            "UNCLOSED_PAREN",
                            f"函数调用 '{tok.value}(...)' 缺少右括号 ')'",
                            cur.line,
                            cur.col,
                            cur.length,
                        )
                    )
                else:
                    self.consume()
                return CallExpr(tok.value, tuple(args), Span(tok.line, tok.col, tok.length))
            return IdentExpr(tok.value, Span(tok.line, tok.col, tok.length))
        if tok.kind == "LPAREN":
            self.consume()
            inner = self.parse_ternary()
            if self.peek().kind != "RPAREN":
                cur = self.peek()
                self.errors.append(
                    Diagnostic("error", "SYNTAX", "UNCLOSED_PAREN", "括号表达式缺少右括号 ')'", cur.line, cur.col, cur.length)
                )
            else:
                self.consume()
            return inner

        self.errors.append(
            Diagnostic(
                "error",
                "SYNTAX",
                "UNEXPECTED_TOKEN",
                f"意外的语法标记 '{tok.value or 'EOF'}'",
                tok.line,
                tok.col,
                tok.length,
            )
        )
        if tok.kind != "EOF":
            self.consume()
        return NumExpr(0.0, Span(tok.line, tok.col, 1))


# ---------------------------------------------------------------------------
# Compiled IR & DAG Representation
# ---------------------------------------------------------------------------

@dataclass
class DagNode:
    id: str
    label: str
    op: str
    stage_index: int
    stage_kind: Literal["INPUT", "EL", "TS", "CS", "GROUP", "OUTPUT"]
    sort_type: SortType
    clock: FieldClock
    warmup_days: int
    inputs: list[str]
    partition_key: str
    cse_reuse_count: int = 0
    scalar_args: dict[str, Any] = field(default_factory=dict)

    def to_api_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "op": self.op,
            "stageIndex": self.stage_index,
            "stageKind": self.stage_kind,
            "sortType": self.sort_type,
            "clock": self.clock,
            "warmupDays": self.warmup_days,
            "inputs": self.inputs,
            "cseReuseCount": self.cse_reuse_count,
            "partitionKey": self.partition_key,
        }


@dataclass
class DagStage:
    stage_index: int
    kind: Literal["INPUT", "EL", "TS", "CS", "GROUP", "OUTPUT"]
    partition_key: str
    universe_scoped: bool
    nodes: list[DagNode]

    def to_api_dict(self) -> dict:
        return {
            "stageIndex": self.stage_index,
            "kind": self.kind,
            "partitionKey": self.partition_key,
            "universeScoped": self.universe_scoped,
            "nodes": [n.to_api_dict() for n in self.nodes],
        }


@dataclass
class CompiledDsl:
    ok: bool
    source: str
    canonical_hash: str
    direction_invariant_hash: str
    diagnostics: list[Diagnostic]
    gate_summary: dict[str, Literal["PASS", "FAIL"]]
    output_sort: SortType | None
    effective_clock: FieldClock | None
    earliest_execution: str | None
    warmup_days: int
    fields_used: list[FieldSpec]
    effective_coverage_start: str | None
    effective_coverage_end: str | None
    dag_nodes: list[DagNode]
    dag_stages: list[DagStage]
    cse_saved_nodes: int
    polars_plan_lines: list[str]
    output_node_id: str | None

    def to_api_dict(self) -> dict:
        return {
            "ok": self.ok,
            "source": self.source,
            "canonicalHash": self.canonical_hash,
            "directionInvariantHash": self.direction_invariant_hash,
            "diagnostics": [d.to_api_dict() for d in self.diagnostics],
            "gateSummary": self.gate_summary,
            "outputSort": self.output_sort,
            "effectiveClock": self.effective_clock,
            "earliestExecution": self.earliest_execution,
            "warmupDays": self.warmup_days,
            "fieldsUsed": [f.to_api_dict() for f in self.fields_used],
            "effectiveCoverageStart": self.effective_coverage_start,
            "effectiveCoverageEnd": self.effective_coverage_end,
            "dagNodes": [n.to_api_dict() for n in self.dag_nodes],
            "dagStages": [s.to_api_dict() for s in self.dag_stages],
            "cseSavedNodes": self.cse_saved_nodes,
            "polarsPlanLines": self.polars_plan_lines,
        }


@dataclass
class _EvalMeta:
    sort_type: SortType
    clock: FieldClock
    warmup_days: int
    node_id: str
    stage_index: int
    stage_kind: Literal["INPUT", "EL", "TS", "CS", "GROUP", "OUTPUT"]
    scalar_value: float | None = None
    ident_name: str | None = None


def _expr_key(expr: Any, env_keys: dict[str, str]) -> str:
    if isinstance(expr, NumExpr):
        return f"num:{expr.value}"
    if isinstance(expr, IdentExpr):
        return env_keys.get(expr.name, f"id:{expr.name}")
    if isinstance(expr, UnaryExpr):
        return f"u:{expr.op}({_expr_key(expr.arg, env_keys)})"
    if isinstance(expr, BinaryExpr):
        return f"b:{expr.op}({_expr_key(expr.left, env_keys)},{_expr_key(expr.right, env_keys)})"
    if isinstance(expr, TernaryExpr):
        return f"t:({_expr_key(expr.cond, env_keys)}?{_expr_key(expr.then_br, env_keys)}:{_expr_key(expr.else_br, env_keys)})"
    if isinstance(expr, CallExpr):
        return f"c:{expr.fn.lower()}({','.join(_expr_key(a, env_keys) for a in expr.args)})"
    return "unknown"


def _direction_invariant_key(expr: Any, env_keys: dict[str, str]) -> str:
    """Strip leading global sign (-x or -1 * x) so mirror signals share directionInvariantHash."""
    while isinstance(expr, UnaryExpr) and expr.op == "-":
        expr = expr.arg
    if isinstance(expr, BinaryExpr) and expr.op == "*":
        if isinstance(expr.left, UnaryExpr) and expr.left.op == "-" and isinstance(expr.left.arg, NumExpr) and abs(expr.left.arg.value) == 1.0:
            return _direction_invariant_key(expr.right, env_keys)
        if isinstance(expr.right, UnaryExpr) and expr.right.op == "-" and isinstance(expr.right.arg, NumExpr) and abs(expr.right.arg.value) == 1.0:
            return _direction_invariant_key(expr.left, env_keys)
    return _expr_key(expr, env_keys)


def _short_label(expr: Any) -> str:
    if isinstance(expr, NumExpr):
        return f"{expr.value:g}"
    if isinstance(expr, IdentExpr):
        return expr.name
    if isinstance(expr, UnaryExpr):
        return f"{expr.op}{_short_label(expr.arg)}"
    if isinstance(expr, BinaryExpr):
        return f"({_short_label(expr.left)} {expr.op} {_short_label(expr.right)})"
    if isinstance(expr, TernaryExpr):
        return f"({_short_label(expr.cond)} ? {_short_label(expr.then_br)} : {_short_label(expr.else_br)})"
    if isinstance(expr, CallExpr):
        return f"{expr.fn}({', '.join(_short_label(a) for a in expr.args)})"
    return "?"


def _extract_signed_number(expr: Any) -> float | None:
    if isinstance(expr, NumExpr):
        return expr.value
    if isinstance(expr, UnaryExpr) and expr.op == "-" and isinstance(expr.arg, NumExpr):
        return -expr.arg.value
    return None


def compile_market_dsl(
    source: str,
    backtest_start: str = "2015-01-02",
    backtest_end: str = "2026-11-25",
    allow_anchor_sensitive_for_audit: bool = False,
) -> CompiledDsl:
    trimmed = source.strip()
    if not trimmed:
        return CompiledDsl(
            ok=False,
            source=source,
            canonical_hash="ast_empty",
            direction_invariant_hash="dir_empty",
            diagnostics=[Diagnostic("error", "SYNTAX", "EMPTY_PROGRAM", "因子表达式为空，请输入至少一条有效 DSL 表达式", 1, 1, 1)],
            gate_summary={"whitelist": "FAIL", "causality": "PASS", "anchorInvariance": "PASS", "typeAndClock": "PASS"},
            output_sort=None,
            effective_clock=None,
            earliest_execution=None,
            warmup_days=0,
            fields_used=[],
            effective_coverage_start=None,
            effective_coverage_end=None,
            dag_nodes=[],
            dag_stages=[],
            cse_saved_nodes=0,
            polars_plan_lines=[],
            output_node_id=None,
        )

    diagnostics: list[Diagnostic] = []
    if len(trimmed) > MAX_EXPRESSION_LENGTH:
        diagnostics.append(
            Diagnostic("error", "SYNTAX", "EXPRESSION_TOO_LONG", f"表达式长度超过上限 {MAX_EXPRESSION_LENGTH} 字符", 1, 1, 1)
        )

    tokens, lex_errors = tokenize(source)
    parser = _Parser(tokens)
    stmts = parser.parse_program()
    diagnostics.extend(lex_errors)
    diagnostics.extend(parser.errors)

    if parser.node_count > MAX_EXPRESSION_NODES:
        diagnostics.append(
            Diagnostic("error", "SYNTAX", "EXPRESSION_TOO_COMPLEX", f"表达式 AST 节点数 ({parser.node_count}) 超过上限 {MAX_EXPRESSION_NODES}", 1, 1, 1)
        )

    env: dict[str, _EvalMeta] = {}
    env_keys: dict[str, str] = {}
    fields_used: dict[str, FieldSpec] = {}
    dag_by_key: dict[str, DagNode] = {}
    dag_nodes: list[DagNode] = []
    cse_saved = 0

    def get_or_create_node(
        key: str,
        *,
        label: str,
        op: str,
        stage_index: int,
        stage_kind: Literal["INPUT", "EL", "TS", "CS", "GROUP", "OUTPUT"],
        sort_type: SortType,
        clock: FieldClock,
        warmup_days: int,
        inputs: list[str],
        partition_key: str,
        scalar_args: dict[str, Any] | None = None,
    ) -> DagNode:
        nonlocal cse_saved
        existing = dag_by_key.get(key)
        if existing is not None:
            existing.cse_reuse_count += 1
            cse_saved += 1
            return existing
        node = DagNode(
            id=f"n{len(dag_nodes)}",
            label=label,
            op=op,
            stage_index=stage_index,
            stage_kind=stage_kind,
            sort_type=sort_type,
            clock=clock,
            warmup_days=warmup_days,
            inputs=inputs,
            partition_key=partition_key,
            scalar_args=scalar_args or {},
        )
        dag_by_key[key] = node
        dag_nodes.append(node)
        return node

    def evaluate(expr: Any) -> _EvalMeta:
        key = _expr_key(expr, env_keys)

        if isinstance(expr, NumExpr):
            node = get_or_create_node(
                key,
                label=f"{expr.value:g}",
                op="LIT",
                stage_index=0,
                stage_kind="INPUT",
                sort_type="Scalar",
                clock="PRE_OPEN_T",
                warmup_days=0,
                inputs=[],
                partition_key="scalar",
                scalar_args={"value": expr.value},
            )
            return _EvalMeta("Scalar", "PRE_OPEN_T", 0, node.id, 0, "INPUT", scalar_value=expr.value)

        if isinstance(expr, IdentExpr):
            if expr.name in env:
                return env[expr.name]
            if expr.name in BLOCKED_STATIC_FIELD_MAP:
                b = BLOCKED_STATIC_FIELD_MAP[expr.name]
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "STATIC_FIREWALL",
                        "STATIC_SNAPSHOT_FORBIDDEN",
                        f"禁止引用静态快照表字段 '{expr.name}'（来源: {b.source_table}）：{b.reason}",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                        "历史回测物理隔离当前静态表，请改用 PIT 日线或 ASOF 季报字段",
                    )
                )
                return _EvalMeta("AnchorInvariant", "CLOSE_T", 0, "", 0, "INPUT")
            spec = FIELD_REGISTRY_MAP.get(expr.name)
            if spec is None:
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "WHITELIST",
                        "UNKNOWN_FIELD",
                        f"未知字段或未定义变量 '{expr.name}'（不在 US_Equity 白名单注册表中）",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                        "请在「01 数据资产与股票池」查看全部白名单字段名",
                    )
                )
                return _EvalMeta("AnchorInvariant", "CLOSE_T", 0, "", 0, "INPUT")
            fields_used[spec.name] = spec
            node = get_or_create_node(
                key,
                label=spec.name,
                op="SCAN_COL",
                stage_index=0,
                stage_kind="INPUT",
                sort_type=spec.sort_type,
                clock=spec.clock,
                warmup_days=0,
                inputs=[],
                partition_key="entity_id, date",
                scalar_args={"column": spec.name},
            )
            return _EvalMeta(spec.sort_type, spec.clock, 0, node.id, 0, "INPUT", ident_name=spec.name)

        if isinstance(expr, UnaryExpr):
            inner = evaluate(expr.arg)
            if inner.sort_type == "Category":
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "TYPE_SYSTEM",
                        "CATEGORY_ARITHMETIC",
                        f"Category 类型不可参与一元运算 '{expr.op}'",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                    )
                )
            out_sort: SortType = "Bool" if expr.op == "!" else inner.sort_type
            stage_idx = max(1, inner.stage_index)
            node = get_or_create_node(
                key,
                label=_short_label(expr),
                op=f"UNARY({expr.op})",
                stage_index=stage_idx,
                stage_kind="EL",
                sort_type=out_sort,
                clock=inner.clock,
                warmup_days=inner.warmup_days,
                inputs=[inner.node_id] if inner.node_id else [],
                partition_key="row-wise",
                scalar_args={"op": expr.op},
            )
            return _EvalMeta(out_sort, inner.clock, inner.warmup_days, node.id, stage_idx, "EL")

        if isinstance(expr, BinaryExpr):
            # Degenerate check: x - x or x / x (prevents constant-noise amplification via cs_rank)
            if expr.op in ("-", "/") and _expr_key(expr.left, env_keys) == _expr_key(expr.right, env_keys):
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "WHITELIST",
                        "DEGENERATE_EXPRESSION",
                        f"退化子表达式拦截：左右操作数完全相同，'{expr.op}' 恒为常数（经排名会放大浮点噪声）",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                    )
                )

            l = evaluate(expr.left)
            r = evaluate(expr.right)
            clock = max_clock(l.clock, r.clock)
            warmup = max(l.warmup_days, r.warmup_days)
            if l.sort_type == "Category" or r.sort_type == "Category":
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "TYPE_SYSTEM",
                        "CATEGORY_ARITHMETIC",
                        f"Category 分类字段不可参与二元运算 '{expr.op}'，仅允许用于 group_* 分组参数",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                        "请使用 group_neutralize(x, sic_code) 或 group_rank(x, sic_code)",
                    )
                )

            op = expr.op
            out_sort: SortType = "AnchorInvariant"
            if op in (">", "<", ">=", "<=", "==", "!=", "&&", "||"):
                if (is_anchor_sensitive(l.sort_type) and r.sort_type == "Scalar") or (
                    is_anchor_sensitive(r.sort_type) and l.sort_type == "Scalar"
                ):
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "ANCHOR_INVARIANCE",
                            "ANCHOR_THRESHOLD_COMPARE",
                            f"禁止将前复权价格（{l.sort_type}/{r.sort_type}）与绝对常量阈值比较",
                            expr.span.line,
                            expr.span.col,
                            expr.span.length,
                            "若需绝对股价阈值过滤（如 >= 5 美元），请使用未复权 raw_c",
                        )
                    )
                out_sort = "Bool"
            elif op in ("+", "-"):
                if l.sort_type == "AdjPrice" and r.sort_type == "AdjPrice":
                    out_sort = "AdjPrice"
                elif l.sort_type == "LogAdjPrice" and r.sort_type == "LogAdjPrice" and op == "-":
                    out_sort = "AnchorInvariant"
                elif (l.sort_type == "AdjPrice" and r.sort_type == "Scalar") or (
                    r.sort_type == "AdjPrice" and l.sort_type == "Scalar"
                ):
                    sv = abs(l.scalar_value) if l.scalar_value is not None else (abs(r.scalar_value) if r.scalar_value is not None else 1.0)
                    if sv > 1e-4:
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "ANCHOR_INVARIANCE",
                                "ANCHOR_ADDITIVE_SCALAR",
                                f"前复权价 AdjPrice 与非微小常量做 '{op}' 运算破坏齐次性，无法消去未来复权锚定",
                                expr.span.line,
                                expr.span.col,
                                expr.span.length,
                                "先做比率或对数收益率消除复权因子，再与常量运算",
                            )
                        )
                    out_sort = "AdjPrice"
                elif is_anchor_sensitive(l.sort_type) or is_anchor_sensitive(r.sort_type):
                    out_sort = l.sort_type if is_anchor_sensitive(l.sort_type) else r.sort_type
                else:
                    out_sort = "AnchorInvariant"
            elif op == "/":
                if l.sort_type == "AdjPrice" and r.sort_type == "AdjPrice":
                    out_sort = "AnchorInvariant"
                elif l.sort_type == "AdjVolume" and r.sort_type == "AdjVolume":
                    out_sort = "AnchorInvariant"
                elif l.sort_type == "AdjPrice" and r.sort_type in ("Scalar", "AnchorInvariant"):
                    out_sort = "AdjPrice"
                elif l.sort_type == "AdjVolume" and r.sort_type in ("Scalar", "AnchorInvariant"):
                    out_sort = "AdjVolume"
                elif is_anchor_sensitive(r.sort_type):
                    out_sort = r.sort_type
                else:
                    out_sort = "AnchorInvariant"
            elif op == "*":
                if (l.sort_type == "AdjPrice" and r.sort_type == "AdjVolume") or (
                    l.sort_type == "AdjVolume" and r.sort_type == "AdjPrice"
                ):
                    diagnostics.append(
                        Diagnostic(
                            "warning",
                            "ANCHOR_INVARIANCE",
                            "PRICE_VOL_PRODUCT_HINT",
                            "tr_c * v 包含分红复权差异，建议直接使用预清洗的 dollar_vol 字段",
                            expr.span.line,
                            expr.span.col,
                            expr.span.length,
                            "直接引用 dollar_vol（锚定无关）",
                        )
                    )
                    out_sort = "AdjPrice"
                elif is_anchor_sensitive(l.sort_type):
                    out_sort = l.sort_type
                elif is_anchor_sensitive(r.sort_type):
                    out_sort = r.sort_type
                else:
                    out_sort = "AnchorInvariant"

            stage_idx = max(1, l.stage_index, r.stage_index)
            node = get_or_create_node(
                key,
                label=_short_label(expr),
                op=f"BIN({op})",
                stage_index=stage_idx,
                stage_kind="EL",
                sort_type=out_sort,
                clock=clock,
                warmup_days=warmup,
                inputs=[x for x in (l.node_id, r.node_id) if x],
                partition_key="row-wise",
                scalar_args={"op": op},
            )
            return _EvalMeta(out_sort, clock, warmup, node.id, stage_idx, "EL")

        if isinstance(expr, TernaryExpr):
            c = evaluate(expr.cond)
            t = evaluate(expr.then_br)
            e = evaluate(expr.else_br)
            clock = max_clock(c.clock, max_clock(t.clock, e.clock))
            warmup = max(c.warmup_days, t.warmup_days, e.warmup_days)
            out_sort = t.sort_type if is_anchor_sensitive(t.sort_type) else e.sort_type
            stage_idx = max(1, c.stage_index, t.stage_index, e.stage_index)
            node = get_or_create_node(
                key,
                label=_short_label(expr),
                op="TERNARY",
                stage_index=stage_idx,
                stage_kind="EL",
                sort_type=out_sort,
                clock=clock,
                warmup_days=warmup,
                inputs=[x for x in (c.node_id, t.node_id, e.node_id) if x],
                partition_key="row-wise",
            )
            return _EvalMeta(out_sort, clock, warmup, node.id, stage_idx, "EL")

        if isinstance(expr, CallExpr):
            fn = expr.fn.lower()
            op_def = OPERATOR_REGISTRY.get(fn)
            if op_def is None:
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "WHITELIST",
                        "UNKNOWN_OPERATOR",
                        f"未注册的算子 '{expr.fn}'（受限安全编译器仅允许白名单算子）",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                        "支持 60+ 算子：ts_corr_v2, ts_beta, ts_residual, ts_mean_if, ts_drawdown, ts_robust_zscore, cs_residual, group_rank 等",
                    )
                )
                return _EvalMeta("AnchorInvariant", "CLOSE_T", 0, "", 1, "EL")

            if not (op_def.min_arity <= len(expr.args) <= op_def.max_arity):
                expected = (
                    str(op_def.min_arity)
                    if op_def.min_arity == op_def.max_arity
                    else f"{op_def.min_arity}..{op_def.max_arity}"
                )
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "TYPE_SYSTEM",
                        "ARITY_MISMATCH",
                        f"算子 '{fn}' 期望 {expected} 个参数，实际传入 {len(expr.args)} 个",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                    )
                )

            # Degenerate self-regression / self-correlation guard
            if fn in {"ts_corr", "ts_corr_v2", "ts_beta", "ts_residual", "cs_residual"} and len(expr.args) >= 2:
                if _expr_key(expr.args[0], env_keys) == _expr_key(expr.args[1], env_keys):
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "WHITELIST",
                            "DEGENERATE_EXPRESSION",
                            f"退化表达式拦截：'{fn}' 的两个输入操作数相同，结果恒为退化常数",
                            expr.span.line,
                            expr.span.col,
                            expr.span.length,
                        )
                    )

            # Gate 2: Causality check on window parameter
            window_val: int | None = None
            added_warmup = 0
            if op_def.window_arg_index is not None and op_def.window_arg_index < len(expr.args):
                w_arg = expr.args[op_def.window_arg_index]
                raw_w = _extract_signed_number(w_arg)
                if raw_w is None or not float(raw_w).is_integer():
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "CAUSALITY",
                            "WINDOW_NOT_INT_LITERAL",
                            f"算子 '{fn}' 的窗口/滞后参数必须为正整数常量，禁止动态表达式",
                            w_arg.span.line,
                            w_arg.span.col,
                            w_arg.span.length,
                            "请输入 1 到 504 之间的正整数，例如 5、20、60",
                        )
                    )
                else:
                    wi = int(raw_w)
                    if wi <= 0:
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "CAUSALITY",
                                "CAUSALITY_VIOLATION",
                                f"检测到前视未来函数！'{fn}' 的滞后/窗口参数 d={wi} <= 0，严格禁止向未来取值",
                                w_arg.span.line,
                                w_arg.span.col,
                                w_arg.span.length,
                                "所有时间序列算子窗口严格闭合于 [t-d+1, t]，d 必须为正整数 (1..504)",
                            )
                        )
                    elif wi < op_def.min_window:
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "CAUSALITY",
                                "WINDOW_TOO_SMALL",
                                f"算子 '{fn}' 的窗口 d={wi} 小于最小要求 {op_def.min_window}",
                                w_arg.span.line,
                                w_arg.span.col,
                                w_arg.span.length,
                            )
                        )
                    elif wi > 504:
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "CAUSALITY",
                                "WINDOW_EXCEEDS_MAX",
                                f"窗口 d={wi} 超出最大上限 504 个交易日",
                                w_arg.span.line,
                                w_arg.span.col,
                                w_arg.span.length,
                            )
                        )
                    else:
                        window_val = wi
                        added_warmup = wi if fn in ("ts_delay", "delay", "ts_delta", "ts_pct_change", "returns") else wi - 1

            # Scalar literal parameter bounds check (e.g., ts_quantile q in [0,1], winsor_mad threshold in (0,20])
            scalar_param_val: float | None = None
            if op_def.scalar_arg_index is not None and op_def.scalar_arg_index < len(expr.args):
                s_arg = expr.args[op_def.scalar_arg_index]
                sv = _extract_signed_number(s_arg)
                if sv is None or not math.isfinite(sv):
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "TYPE_SYSTEM",
                            "SCALAR_LITERAL_REQUIRED",
                            f"算子 '{fn}' 的第 {op_def.scalar_arg_index + 1} 个参数必须是有限数值常量",
                            s_arg.span.line,
                            s_arg.span.col,
                            s_arg.span.length,
                        )
                    )
                else:
                    if op_def.scalar_bounds is not None:
                        lo_b, hi_b = op_def.scalar_bounds
                        if not (lo_b <= sv <= hi_b):
                            diagnostics.append(
                                Diagnostic(
                                    "error",
                                    "TYPE_SYSTEM",
                                    "SCALAR_OUT_OF_RANGE",
                                    f"算子 '{fn}' 的参数值 {sv} 超出允许范围 [{lo_b}, {hi_b}]",
                                    s_arg.span.line,
                                    s_arg.span.col,
                                    s_arg.span.length,
                                )
                            )
                    scalar_param_val = sv

            arg_metas: list[_EvalMeta] = []
            for idx, a in enumerate(expr.args):
                if idx == op_def.window_arg_index or idx == op_def.scalar_arg_index:
                    arg_metas.append(_EvalMeta("Scalar", "PRE_OPEN_T", 0, "", 0, "INPUT"))
                else:
                    arg_metas.append(evaluate(a))

            # Gate 4: Group argument validation (Category column OR discrete Bool expression!)
            group_col_name: str | None = None
            group_node_id: str | None = None
            if op_def.group_arg_index is not None and op_def.group_arg_index < len(arg_metas):
                g_meta = arg_metas[op_def.group_arg_index]
                if g_meta.sort_type == "Category":
                    group_col_name = g_meta.ident_name
                elif g_meta.sort_type == "Bool":
                    # Discrete boolean expression (e.g., gt(vol_ratio, 1)) is a valid discrete group key!
                    group_node_id = g_meta.node_id
                else:
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "TYPE_SYSTEM",
                            "EXPECTED_CATEGORY_OR_BOOL_GROUP",
                            f"算子 '{fn}' 的第 {op_def.group_arg_index + 1} 个分组参数必须是 Category 字段（如 sic_code）或离散布尔条件（如 gt(x, 0)），当前类型为 {g_meta.sort_type}",
                            expr.args[op_def.group_arg_index].span.line,
                            expr.args[op_def.group_arg_index].span.col,
                            expr.args[op_def.group_arg_index].span.length,
                        )
                    )
            else:
                for idx, m in enumerate(arg_metas):
                    if m.sort_type == "Category":
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "TYPE_SYSTEM",
                                "UNEXPECTED_CATEGORY_ARG",
                                f"算子 '{fn}' 不可接受 Category 类型作为数值参数",
                                expr.args[idx].span.line,
                                expr.args[idx].span.col,
                                expr.args[idx].span.length,
                            )
                        )

            primary = arg_metas[0] if arg_metas else _EvalMeta("AnchorInvariant", "PRE_OPEN_T", 0, "", 0, "INPUT")
            out_sort: SortType = primary.sort_type

            # Gate 3: Two-Sorted Adjustment-Anchor Invariance rules (arXiv:2611.07751)
            if op_def.anchor_behavior == "CANCEL_TO_INVARIANT":
                out_sort = "AnchorInvariant"
            elif op_def.anchor_behavior == "BOOL_OUT":
                # Check if comparing AdjPrice with absolute Scalar
                if len(arg_metas) >= 2 and (
                    (is_anchor_sensitive(arg_metas[0].sort_type) and arg_metas[1].sort_type == "Scalar")
                    or (is_anchor_sensitive(arg_metas[1].sort_type) and arg_metas[0].sort_type == "Scalar")
                ):
                    diagnostics.append(
                        Diagnostic(
                            "error",
                            "ANCHOR_INVARIANCE",
                            "ANCHOR_THRESHOLD_COMPARE",
                            f"禁止用 '{fn}' 将前复权价与绝对常量阈值比较（请使用未复权 raw_c）",
                            expr.span.line,
                            expr.span.col,
                            expr.span.length,
                        )
                    )
                out_sort = "Bool"
            elif op_def.anchor_behavior == "LOG_SHIFT":
                out_sort = "LogAdjPrice" if primary.sort_type == "AdjPrice" else "AnchorInvariant"
            elif op_def.anchor_behavior == "PAIRWISE_CORR":
                out_sort = "AnchorInvariant"
            elif op_def.anchor_behavior == "PRESERVE_SECOND":
                # where(cond, a, b) / if_else(cond, a, b) -> inherits anchor sensitivity from branches a/b
                b1 = arg_metas[1].sort_type if len(arg_metas) > 1 else "AnchorInvariant"
                b2 = arg_metas[2].sort_type if len(arg_metas) > 2 else "AnchorInvariant"
                out_sort = b1 if is_anchor_sensitive(b1) else (b2 if is_anchor_sensitive(b2) else "AnchorInvariant")
            elif op_def.anchor_behavior == "PRESERVE":
                if fn == "ts_delta" and primary.sort_type == "LogAdjPrice":
                    out_sort = "AnchorInvariant"
                else:
                    out_sort = primary.sort_type
            elif op_def.anchor_behavior == "REQUIRE_INVARIANT":
                # Check all numeric operands (for pairwise ops like ts_beta / ts_residual / cs_residual)
                check_metas = [
                    m for idx, m in enumerate(arg_metas)
                    if idx not in (op_def.window_arg_index, op_def.group_arg_index, op_def.scalar_arg_index)
                ]
                for cm in check_metas:
                    if is_anchor_sensitive(cm.sort_type) and not allow_anchor_sensitive_for_audit:
                        diagnostics.append(
                            Diagnostic(
                                "error",
                                "ANCHOR_INVARIANCE",
                                "ANCHOR_LEAKAGE_ERROR",
                                f"复权锚定泄漏拦截（arXiv:2611.07751）：未消去未来复权因子的 {cm.sort_type} 禁止进入 '{fn}'！",
                                expr.span.line,
                                expr.span.col,
                                expr.span.length,
                                "请先用 returns(tr_c, d)、log(tr_c / ts_delay(tr_c, 1))、ts_drawdown 或 ts_robust_zscore 消去复权缩放因子，或改用 raw_c",
                            )
                        )
                        break
                out_sort = "AnchorInvariant"

            clock: FieldClock = "PRE_OPEN_T"
            max_in_warmup = 0
            stage_idx = 1
            for m in arg_metas:
                clock = max_clock(clock, m.clock)
                max_in_warmup = max(max_in_warmup, m.warmup_days)
                if not m.node_id:
                    continue
                if op_def.stage == "EL":
                    stage_idx = max(stage_idx, m.stage_index)
                elif m.stage_kind in ("INPUT", "EL"):
                    stage_idx = max(stage_idx, max(1, m.stage_index))
                else:
                    stage_idx = max(stage_idx, m.stage_index + 1)

            total_warmup = max_in_warmup + added_warmup
            group_label = group_col_name or (f"expr:{group_node_id}" if group_node_id else "group")
            partition_key = (
                "entity_id (order by date)"
                if op_def.stage == "TS"
                else "date [universe_mask]"
                if op_def.stage == "CS"
                else f"date, {group_label} [universe_mask]"
                if op_def.stage == "GROUP"
                else "row-wise"
            )

            scalar_args: dict[str, Any] = {}
            if window_val is not None:
                scalar_args["window"] = window_val
            if group_col_name is not None:
                scalar_args["group_col"] = group_col_name
            if group_node_id is not None:
                scalar_args["group_node_id"] = group_node_id
            if scalar_param_val is not None:
                scalar_args["scalar"] = scalar_param_val
            if fn == "cs_winsorize" and len(expr.args) == 2:
                v2 = _extract_signed_number(expr.args[1])
                if v2 is not None:
                    scalar_args["n_mad"] = v2
            if fn == "clip" and len(expr.args) == 3:
                lo_v = _extract_signed_number(expr.args[1])
                hi_v = _extract_signed_number(expr.args[2])
                if lo_v is not None:
                    scalar_args["lo"] = lo_v
                if hi_v is not None:
                    scalar_args["hi"] = hi_v
            if fn == "fillna" and len(expr.args) == 2:
                fv = _extract_signed_number(expr.args[1])
                if fv is not None:
                    scalar_args["fill_value"] = fv

            node_inputs = [
                m.node_id
                for idx, m in enumerate(arg_metas)
                if m.node_id
                and idx != op_def.window_arg_index
                and idx != op_def.scalar_arg_index
                and not (idx == op_def.group_arg_index and group_col_name is not None)
            ]
            node = get_or_create_node(
                key,
                label=_short_label(expr),
                op=fn,
                stage_index=stage_idx,
                stage_kind=op_def.stage,
                sort_type=out_sort,
                clock=clock,
                warmup_days=total_warmup,
                inputs=node_inputs,
                partition_key=partition_key,
                scalar_args=scalar_args,
            )
            return _EvalMeta(out_sort, clock, total_warmup, node.id, stage_idx, op_def.stage)

        return _EvalMeta("AnchorInvariant", "CLOSE_T", 0, "", 1, "EL")

    last_meta: _EvalMeta | None = None
    last_expr: Any = None
    for stmt in stmts:
        meta = evaluate(stmt.expr)
        if stmt.target:
            if stmt.target in FIELD_REGISTRY_MAP:
                diagnostics.append(
                    Diagnostic(
                        "warning",
                        "WHITELIST",
                        "SHADOWS_DATA_FIELD",
                        f"局部变量 '{stmt.target}' 与原始数据字段重名，建议改名以避免歧义",
                        stmt.span.line,
                        stmt.span.col,
                        stmt.span.length,
                    )
                )
            env[stmt.target] = meta
            env_keys[stmt.target] = _expr_key(stmt.expr, env_keys)
        last_meta = meta
        last_expr = stmt.expr

    if last_meta is not None:
        if is_anchor_sensitive(last_meta.sort_type) and not allow_anchor_sensitive_for_audit:
            sp = stmts[-1].span if stmts else Span(1, 1, 1)
            diagnostics.append(
                Diagnostic(
                    "error",
                    "ANCHOR_INVARIANCE",
                    "OUTPUT_NOT_ANCHOR_INVARIANT",
                    f"最终输出信号类型为 {last_meta.sort_type}，尚未消去未来复权锚定因子！横截面因子输出必须认证为 AnchorInvariant",
                    sp.line,
                    sp.col,
                    sp.length,
                    "请用 returns、对数差分、ts_drawdown 或 ts_robust_zscore 消去复权缩放后再输出",
                )
            )
        elif last_meta.sort_type == "Category":
            sp = stmts[-1].span if stmts else Span(1, 1, 1)
            diagnostics.append(
                Diagnostic(
                    "error",
                    "TYPE_SYSTEM",
                    "OUTPUT_IS_CATEGORY",
                    "最终输出信号不能是 Category 分类类型，必须是数值型信号",
                    sp.line,
                    sp.col,
                    sp.length,
                )
            )

    fields_list = list(fields_used.values())
    eff_cov_start = "2003-09-10"
    eff_cov_end = "2026-11-25"
    for f in fields_list:
        if f.coverage_start > eff_cov_start:
            eff_cov_start = f.coverage_start
        if f.coverage_end and f.coverage_end < eff_cov_end:
            eff_cov_end = f.coverage_end
        if f.coverage_start > backtest_start:
            diagnostics.append(
                Diagnostic(
                    "warning",
                    "COVERAGE",
                    "COVERAGE_START_BOUNDARY",
                    f"字段 '{f.name}' 有效起始日为 {f.coverage_start}（晚于回测起点 {backtest_start}），此前区间将安全置为 NULL",
                    1,
                    1,
                    1,
                    f"建议将回测起点调整至 {f.coverage_start} 之后，或关注早期覆盖率",
                )
            )
        if f.coverage_end and f.coverage_end < backtest_end:
            diagnostics.append(
                Diagnostic(
                    "warning",
                    "COVERAGE",
                    "COVERAGE_END_BOUNDARY",
                    f"字段 '{f.name}' 覆盖截止于 {f.coverage_end}（早于回测终点 {backtest_end}），此后数据不可用",
                    1,
                    1,
                    1,
                    f"历史季报仅覆盖至 2020-04-04，请将研究区间截止日设为 <= {f.coverage_end}",
                )
            )

    stage_buckets: dict[int, list[DagNode]] = {}
    for node in dag_nodes:
        stage_buckets.setdefault(node.stage_index, []).append(node)

    dag_stages: list[DagStage] = []
    for s_idx in sorted(stage_buckets.keys()):
        nodes_in_s = stage_buckets[s_idx]
        primary_kind = next(
            (n.stage_kind for n in nodes_in_s if n.stage_kind in ("GROUP", "CS", "TS")),
            nodes_in_s[0].stage_kind,
        )
        dag_stages.append(
            DagStage(
                stage_index=s_idx,
                kind=primary_kind,
                partition_key=nodes_in_s[0].partition_key,
                universe_scoped=primary_kind in ("CS", "GROUP"),
                nodes=nodes_in_s,
            )
        )

    output_node_id = last_meta.node_id if last_meta else None
    if last_meta and last_meta.node_id:
        out_stage_idx = (dag_stages[-1].stage_index + 1) if dag_stages else 1
        out_node = DagNode(
            id="n_out",
            label="SIGNAL_OUT",
            op="EMIT_SIGNAL",
            stage_index=out_stage_idx,
            stage_kind="OUTPUT",
            sort_type=last_meta.sort_type,
            clock=last_meta.clock,
            warmup_days=last_meta.warmup_days,
            inputs=[last_meta.node_id],
            partition_key="date, entity_id [universe_mask]",
        )
        dag_nodes.append(out_node)
        dag_stages.append(
            DagStage(
                stage_index=out_stage_idx,
                kind="OUTPUT",
                partition_key="date, entity_id [universe_mask]",
                universe_scoped=True,
                nodes=[out_node],
            )
        )

    polars_lines = [
        f"# DuckDB Read-Only Arrow Scan (auto warmup lookback = {last_meta.warmup_days if last_meta else 0} trading days)",
        f"lf = scan_pit_panel(cols=[{', '.join(repr(f.name) for f in fields_list)}], warmup_days={last_meta.warmup_days if last_meta else 0})",
    ]
    for st in dag_stages:
        if st.kind in ("INPUT", "OUTPUT"):
            continue
        scope_note = "  # universe_mask applied BEFORE CS/GROUP" if st.universe_scoped else ""
        polars_lines.append(f"# Stage {st.stage_index} [{st.kind}] partition_by=({st.partition_key}){scope_note}")
        for nd in st.nodes:
            reuse = f" [CSE x{nd.cse_reuse_count + 1}]" if nd.cse_reuse_count > 0 else ""
            polars_lines.append(f'lf = lf.with_columns({nd.op}(...).alias("{nd.id}"))  # {nd.sort_type}{reuse}')
    polars_lines.append(
        f'lf = lf.select(["date", "entity_id", pl.col("{output_node_id or "n0"}").alias("signal")]).filter(pl.col("in_universe"))'
    )

    def has_err(gates: tuple[str, ...]) -> bool:
        return any(d.severity == "error" and d.gate in gates for d in diagnostics)

    gate_summary: dict[str, Literal["PASS", "FAIL"]] = {
        "whitelist": "FAIL" if has_err(("SYNTAX", "WHITELIST", "STATIC_FIREWALL")) else "PASS",
        "causality": "FAIL" if has_err(("CAUSALITY",)) else "PASS",
        "anchorInvariance": "FAIL" if has_err(("ANCHOR_INVARIANCE",)) else "PASS",
        "typeAndClock": "FAIL" if has_err(("TYPE_SYSTEM",)) else "PASS",
    }

    ok = not any(d.severity == "error" for d in diagnostics)
    eff_clock = last_meta.clock if last_meta else None
    earliest_exec = (
        "T Open (tr_o[t]) — 盘前已披露"
        if eff_clock == "PRE_OPEN_T"
        else "T Safe-VWAP / T Close（盘中开盘后）"
        if eff_clock == "OPEN_T"
        else "T+1 Open (tr_o[t+1]) 或 T+1 Safe-VWAP（严格禁止 T 日同收盘建仓）"
        if eff_clock == "CLOSE_T"
        else None
    )

    canonical_digest = hashlib.sha256(re.sub(r"\s+", "", trimmed).encode("utf-8")).hexdigest()[:16]
    dir_key = _direction_invariant_key(last_expr, env_keys) if last_expr is not None else trimmed
    dir_digest = hashlib.sha256(dir_key.encode("utf-8")).hexdigest()[:16]

    return CompiledDsl(
        ok=ok,
        source=source,
        canonical_hash=f"ast_{canonical_digest}",
        direction_invariant_hash=f"dir_{dir_digest}",
        diagnostics=diagnostics,
        gate_summary=gate_summary,
        output_sort=last_meta.sort_type if last_meta else None,
        effective_clock=eff_clock,
        earliest_execution=earliest_exec,
        warmup_days=last_meta.warmup_days if last_meta else 0,
        fields_used=fields_list,
        effective_coverage_start=eff_cov_start,
        effective_coverage_end=eff_cov_end,
        dag_nodes=dag_nodes,
        dag_stages=dag_stages,
        cse_saved_nodes=cse_saved,
        polars_plan_lines=polars_lines,
        output_node_id=output_node_id,
    )


# ---------------------------------------------------------------------------
# Restricted Account Risk DSL Compiler & Zero-Eval AST Evaluator
# ---------------------------------------------------------------------------

ACCOUNT_RISK_VARS: dict[str, str] = {
    "acct_dd": "账户当前高水位回撤（<= 0）",
    "acct_hwm_days": "距历史净值高水位的交易日数",
    "acct_vol_20d": "账户过去 20 日年化实现波动率",
    "acct_vol_60d": "账户过去 60 日年化实现波动率",
    "acct_gross_lev": "当前总杠杆倍数",
    "acct_net_exp": "当前净敞口比例",
    "acct_cash_ratio": "当前现金占总权益比例",
    "regime_yield_spread": "当日美债利差 (yield_10_year - yield_3_month)",
    "regime_mkt_vol": "当日池内横截面市场实现波动率",
    "regime_cpi_yoy": "按 cpi_available_date 对齐的 CPI 同比",
    "regime_vix": "当日 CBOE VIX 收盘",
}

ACCOUNT_RISK_FUNCS = frozenset({"if", "where", "clip", "min", "max", "abs", "smooth_step"})


@dataclass
class CompiledAccountRiskDsl:
    ok: bool
    diagnostics: list[Diagnostic]
    referenced_vars: list[str]
    normalized_expr: str
    ast: Any = None

    def to_api_dict(self) -> dict:
        return {
            "ok": self.ok,
            "diagnostics": [d.to_api_dict() for d in self.diagnostics],
            "referencedVars": self.referenced_vars,
            "normalizedExpr": self.normalized_expr,
        }


def compile_account_risk_dsl(source: str) -> CompiledAccountRiskDsl:
    trimmed = source.strip()
    if not trimmed:
        return CompiledAccountRiskDsl(
            ok=False,
            diagnostics=[Diagnostic("error", "SYNTAX", "EMPTY_RISK_DSL", "账户风控表达式不能为空", 1, 1, 1)],
            referenced_vars=[],
            normalized_expr="",
            ast=None,
        )

    tokens, lex_errors = tokenize(trimmed)
    parser = _Parser(tokens)
    stmts = parser.parse_program()
    diagnostics: list[Diagnostic] = [*lex_errors, *parser.errors]
    referenced: set[str] = set()

    def walk(expr: Any) -> None:
        if isinstance(expr, NumExpr):
            return
        if isinstance(expr, IdentExpr):
            if expr.name in ACCOUNT_RISK_VARS:
                referenced.add(expr.name)
            else:
                looks_future = bool(re.search(r"future|next|lead|t_plus|forward|label", expr.name, re.I))
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "CAUSALITY" if looks_future else "WHITELIST",
                        "FUTURE_STATE_FORBIDDEN" if looks_future else "UNKNOWN_ACCOUNT_VAR",
                        f"严格禁止在账户风控层引用未来变量 '{expr.name}'！仅允许读取 t 日盘后冻结的 AccountState"
                        if looks_future
                        else f"未知账户状态变量 '{expr.name}'",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                    )
                )
        elif isinstance(expr, UnaryExpr):
            walk(expr.arg)
        elif isinstance(expr, BinaryExpr):
            walk(expr.left)
            walk(expr.right)
        elif isinstance(expr, TernaryExpr):
            walk(expr.cond)
            walk(expr.then_br)
            walk(expr.else_br)
        elif isinstance(expr, CallExpr):
            fn = expr.fn.lower()
            if fn not in ACCOUNT_RISK_FUNCS:
                diagnostics.append(
                    Diagnostic(
                        "error",
                        "WHITELIST",
                        "FORBIDDEN_RISK_FUNC",
                        f"账户风控 DSL 禁止函数 '{expr.fn}'，仅允许: {', '.join(sorted(ACCOUNT_RISK_FUNCS))}",
                        expr.span.line,
                        expr.span.col,
                        expr.span.length,
                    )
                )
            for a in expr.args:
                walk(a)

    root_ast = stmts[-1].expr if stmts else None
    if root_ast is not None:
        walk(root_ast)

    ok = (root_ast is not None) and (not any(d.severity == "error" for d in diagnostics))
    return CompiledAccountRiskDsl(
        ok=ok,
        diagnostics=diagnostics,
        referenced_vars=sorted(referenced),
        normalized_expr=re.sub(r"\s+", " ", trimmed),
        ast=root_ast if ok else None,
    )


def eval_account_risk_dsl(compiled: CompiledAccountRiskDsl, state: dict[str, float]) -> float:
    """Safely evaluate compiled Account Risk DSL AST on frozen day-t AccountState (zero eval)."""
    if not compiled.ok or compiled.ast is None:
        return 1.0

    def _ev(expr: Any) -> float:
        if isinstance(expr, NumExpr):
            return float(expr.value)
        if isinstance(expr, IdentExpr):
            val = state.get(expr.name, 0.0)
            return 0.0 if (val is None or math.isnan(val)) else float(val)
        if isinstance(expr, UnaryExpr):
            v = _ev(expr.arg)
            return (0.0 if v != 0.0 else 1.0) if expr.op == "!" else -v
        if isinstance(expr, BinaryExpr):
            l = _ev(expr.left)
            r = _ev(expr.right)
            op = expr.op
            if op == "+": return l + r
            if op == "-": return l - r
            if op == "*": return l * r
            if op == "/": return 0.0 if abs(r) < 1e-12 else l / r
            if op == ">": return 1.0 if l > r else 0.0
            if op == "<": return 1.0 if l < r else 0.0
            if op == ">=": return 1.0 if l >= r else 0.0
            if op == "<=": return 1.0 if l <= r else 0.0
            if op == "==": return 1.0 if abs(l - r) < 1e-12 else 0.0
            if op == "!=": return 1.0 if abs(l - r) >= 1e-12 else 0.0
            if op == "&&": return 1.0 if (l != 0.0 and r != 0.0) else 0.0
            if op == "||": return 1.0 if (l != 0.0 or r != 0.0) else 0.0
            return 0.0
        if isinstance(expr, TernaryExpr):
            return _ev(expr.then_br) if _ev(expr.cond) != 0.0 else _ev(expr.else_br)
        if isinstance(expr, CallExpr):
            fn = expr.fn.lower()
            vals = [_ev(a) for a in expr.args]
            if fn in ("if", "where") and len(vals) == 3:
                return vals[1] if vals[0] != 0.0 else vals[2]
            if fn == "clip" and len(vals) == 3:
                return max(vals[1], min(vals[2], vals[0]))
            if fn == "min" and vals:
                return min(vals)
            if fn == "max" and vals:
                return max(vals)
            if fn == "abs" and vals:
                return abs(vals[0])
            if fn == "smooth_step" and len(vals) == 3:
                edge0, edge1, x = vals[0], vals[1], vals[2]
                if abs(edge1 - edge0) < 1e-12:
                    return 0.0
                t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
                return t * t * (3.0 - 2.0 * t)
        return 1.0

    out = _ev(compiled.ast)
    if math.isnan(out) or math.isinf(out):
        return 1.0
    return float(max(0.0, min(2.0, out)))
