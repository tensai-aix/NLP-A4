"""可重复的故障计划与每次问答独立的注入状态。"""

import hashlib
import json
import re
import sqlite3
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sql_query_executor import QueryTimeoutError, RateLimitError, strip_literals_and_comments


FAULT_KINDS = (
    "clean", "timeout_once", "rate_limit_once", "invalid_args_once",
    "unknown_column_once", "timeout_always", "timeout_twice", "timeout_thrice",
    "rate_limit_twice", "rate_limit_thrice", "timeout_then_column",
    "model_column_once", "model_column_twice", "model_column_thrice", "model_syntax_once",
)


def fault_sequence(kind: str) -> tuple[str, ...]:
    """给出计划中的错误顺序，持续超时的首次触发即可确认暴露。"""
    if kind == "clean":
        return ()
    if kind == "timeout_then_column":
        return ("timeout", "unknown_column")
    name, _, suffix = kind.rpartition("_")
    name = {"model_column": "unknown_column", "model_syntax": "syntax_error"}.get(name, name)
    return (name,) * {"twice": 2, "thrice": 3}.get(suffix, 1)


def visible_error(sql: str, kind: str, columns: set[str]) -> str:
    """只改一处可见 SQL，保留字面量和注释，不嵌套原始正确子查询。"""
    tokens = re.finditer(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|\x60[^\x60]*\x60|\[[^\]]*\]|--[^\n]*|/\*.*?\*/|\b\w+\b|\*""",
                         sql, re.S)
    words = [t for t in tokens if t[0][0].isalnum() or t[0] == "*"]
    select = next((t for t in words if t[0].upper() == "SELECT"), None)
    if not select:
        return sql
    if kind == "model_syntax_once":
        return sql[:select.end()] + " ," + sql[select.end():]
    column = next((t for t in words if t.start() > select.end() and t[0].lower() in columns), None)
    if column:
        return sql[:column.start()] + column[0] + "x" + sql[column.end():]
    star = next((t for t in words if t[0] == "*"), None)
    if star:
        return sql[:star.start()] + "missing_id" + sql[star.end():]
    return sql[:select.end()] + " missing_id," + sql[select.end():]


def _with_unknown_column(sql: str, column: str | None = None) -> str:
    """保留原查询作为子查询，并在外层引用默认或自定义字段。"""
    # 去掉语句末尾的分号，保留字符串中的分号和尾注释。
    for index, char in enumerate(sql):
        if char == ";" and sqlite3.complete_statement(sql[:index + 1]):
            sql = sql[:index] + sql[index + 1:]
            break
    reference = "a4_missing_scope.a4_missing_column"
    if column is not None:
        # 将整个输入视为一个字段名，保留空格和引号等字符。
        identifier = '"' + column.replace('"', '""') + '"'
        reference = f"a4_original_query.{identifier}"
    return f"SELECT {reference}\nFROM (\n{sql}\n) AS a4_original_query"


@dataclass(frozen=True)
class FaultPlan:
    kind: str = "clean"
    target_call: int = 1
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """校验故障和配置的对应关系，并保存一份独立的配置。"""
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"Unknown fault kind: {self.kind}")
        if type(self.target_call) is not int or self.target_call < 1:
            raise ValueError("target_call must be a positive integer")
        if not isinstance(self.config, dict):
            raise ValueError("故障配置必须是 JSON 对象。")
        allowed = {"invalid_args_once": {"args"}, "unknown_column_once": {"column"}}
        if self.config.keys() - allowed.get(self.kind, set()):
            raise ValueError("invalid_args_once 只接受 args，unknown_column_once 只接受 column。")
        if "column" in self.config:
            name = self.config["column"]
            if not isinstance(name, str) or not name.strip() or any(ord(char) < 32 for char in name):
                raise ValueError("column 必须是非空字段名，且不能含控制字符。")
        object.__setattr__(self, "config", deepcopy(self.config))

    @classmethod
    def from_file(cls, kind: str, target_call: int, path: Path) -> "FaultPlan":
        """从 UTF-8 JSON 文件读取配置，并按故障类型校验。"""
        return cls(kind, target_call, json.loads(path.read_text(encoding="utf-8-sig")))


class FaultController:
    def __init__(self, plan: FaultPlan):
        self.plan = plan
        self.reset()

    def reset(self):
        self._parsed_calls = 0
        self._validated_calls = 0
        self._events = []

    @property
    def trigger_count(self) -> int:
        return len(self._events)

    def snapshot(self) -> dict:
        return {
            "kind": self.plan.kind,
            "target_call": self.plan.target_call,
            "config": deepcopy(self.plan.config),
            "triggered": bool(self._events),
            "trigger_count": self.trigger_count,
            "events": deepcopy(self._events),
        }

    def corrupt_proposal(self, args: Any, columns: set[str]) -> Any:
        """模拟模型自身写错，所有策略在历史和重发时都只见到错误版本。"""
        kind = self.plan.kind
        if not kind.startswith("model_") or self._parsed_calls + 1 < self.plan.target_call:
            return args
        if self.trigger_count >= len(fault_sequence(kind)):
            return args
        if not isinstance(args, dict) or set(args) != {"sql"} or not isinstance(args["sql"], str):
            return args
        return {"sql": visible_error(args["sql"], kind, columns)}

    def before_execute(self, call: dict, args: Any, *, visible=False) -> Any:
        """按成功解析的调用计数，在执行器校验之前修改目标参数。"""
        self._parsed_calls += 1
        if visible:
            self._record(self._parsed_calls, self._parsed_calls, args["sql"], args, args, call.get("id"))
            return args
        if self._parsed_calls != self.plan.target_call:
            return args
        sql = args.get("sql") if isinstance(args, dict) else None
        if self.plan.kind == "invalid_args_once":
            # args 替换整个工具入参，允许空对象、null 或其他 JSON 值。
            actual = deepcopy(self.plan.config.get("args", {"sql": 123}))
        elif self.plan.kind == "unknown_column_once":
            if not isinstance(sql, str) or args.keys() != {"sql"}:
                return args
            # 只改写单条候选查询，已有的参数和只读校验继续由执行器负责。
            code = strip_literals_and_comments(sql).strip().rstrip(";").strip()
            if not re.match(r"(?:SELECT|WITH)\b", code, re.IGNORECASE) or ";" in code:
                return args
            actual = {"sql": _with_unknown_column(sql, self.plan.config.get("column"))}
        else:
            return args
        self._record(self._parsed_calls, self._parsed_calls, sql, args, actual, call.get("id"))
        return actual

    def executor_hook(self, ctx: dict) -> dict:
        """在校验后按计划注入连续瞬时故障或第二步字段故障。"""
        self._validated_calls += 1
        kind = self.plan.kind
        if not kind.startswith(("timeout_", "rate_limit_")) or self._validated_calls < self.plan.target_call:
            return ctx
        sequence = fault_sequence(kind)
        if kind != "timeout_always" and self.trigger_count >= len(sequence):
            return ctx
        current = sequence[min(self.trigger_count, len(sequence) - 1)]
        if current == "unknown_column":
            actual = {"sql": _with_unknown_column(ctx["sql"])}
            self._record(ctx["call_index"], self._validated_calls, ctx["sql"], ctx["args"], actual)
            return {**ctx, **actual, "fault_injected": kind}
        self._record(ctx["call_index"], self._validated_calls, ctx["sql"], ctx["args"], ctx["args"])
        if current == "rate_limit":
            raise RateLimitError("Simulated database rate limit")
        raise QueryTimeoutError("Simulated database timeout")

    @property
    def last_event(self):
        """仅供适配层记录本次实际执行入参。"""
        return deepcopy(self._events[-1])

    def _record(self, call_index, eligible_index, sql, proposed_args, actual_args, call_id=None):
        self._events.append({
            "kind": self.plan.kind,
            "call_index": call_index,
            "eligible_index": eligible_index,
            "call_id": call_id,
            "sql_fingerprint": hashlib.sha256(sql.encode("utf-8")).hexdigest() if isinstance(sql, str) else None,
            "proposed_args": deepcopy(proposed_args),
            "actual_args": deepcopy(actual_args),
        })
