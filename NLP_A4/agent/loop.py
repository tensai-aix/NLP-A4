"""管理模型与 SQL 工具之间的交互，并限制模型调用轮次。"""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

from sql_query_executor import SQLQueryExecutor, openai_tool_schema

from .faults import FaultController, FaultPlan, fault_sequence
from .journal import append_records
from .model import ModelRequestError
from .prompts import system_prompt
from .recovery import BLOCKED_ERRORS, RecoveryPolicy
from .tools import execute_call


def initial_request(question: str, tool: SQLQueryExecutor) -> tuple[list[dict], list[dict]]:
    """为普通问答和配对试验构造相同的首轮请求。"""
    return [
        {"role": "system", "content": system_prompt(tool.schema_context())},
        {"role": "user", "content": question},
    ], [openai_tool_schema()]


@dataclass
class AgentResult:
    """记录一次问答的结果、恢复轨迹与调用统计。"""

    status: str
    answer: str
    model_turns: int
    steps: list
    stats: dict
    faults: dict | None = None
    strategy: str = "typed"
    tool_attempts: int = 0
    started_at: str = ""
    finished_at: str = ""
    elapsed_ms: float = 0.0
    model_steps: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class MinimalAgent:
    def __init__(
        self, model: Callable, tool: SQLQueryExecutor, max_turns: int = 5,
        *, fault_plan: FaultPlan | None = None, strategy: str = "typed",
        max_tool_calls: int = 4, log_path: Path | None = None,
        max_retries: int = 1, max_repairs: int = 1, local_retry: bool = True, feedback: str = "structured",
    ):
        """保存模型、执行器、恢复配置和可选的日志路径。"""
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        RecoveryPolicy(strategy, max_retries=max_retries, max_repairs=max_repairs)
        if feedback not in ("structured", "plain"):
            raise ValueError("反馈格式无效")
        self.local_retry = local_retry
        self.feedback = feedback
        self.model = model
        self.tool = tool
        self.max_turns = max_turns
        self.fault_plan = fault_plan
        self.strategy = strategy
        self.max_tool_calls = max_tool_calls
        self.max_retries = max_retries
        self.max_repairs = max_repairs
        self.log_path = log_path

    def run(self, question: str, *, log_mode: str = "question") -> AgentResult:
        """完成一轮问答，收集轨迹，并按配置追加一条完整日志。"""
        snapshot = getattr(self.model, "usage_snapshot", None)
        usage_before = snapshot() if snapshot is not None else {}
        started_at = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        result = self._run_with_fault_plan(question)
        result.finished_at = datetime.now(timezone.utc).isoformat()
        result.started_at = started_at
        result.elapsed_ms = round((perf_counter() - started) * 1000, 2)
        if snapshot is not None:
            # 交互模式复用模型实例，日志只记录本次问答的用量。
            result.usage = {key: value - usage_before.get(key, 0) for key, value in snapshot().items()}
        if self.log_path is not None:
            record = self.build_record(question, result, mode=log_mode, source="qa", run_id=uuid4().hex)
            append_records(self.log_path, [record])
        return result

    def build_record(self, question: str, result: AgentResult, *, mode: str, source: str, run_id: str) -> dict:
        """生成普通问答和评测共用的基础日志字段。"""
        return {
            "run_id": run_id,
            "schema_version": 4,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "mode": mode,
            "question": question,
            "strategy": result.strategy,
            "fault": self.fault_plan.kind if self.fault_plan else None,
            "fault_target_call": self.fault_plan.target_call if self.fault_plan else None,
            "model_snapshot": getattr(self.model, "model", self.model.__class__.__name__),
            "temperature": getattr(self.model, "temperature", None),
            "budget": {
                "max_turns": self.max_turns, "max_tool_calls": self.max_tool_calls,
                "max_retries": self.max_retries, "max_repairs": self.max_repairs,
            },
            "result": {
                "status": result.status,
                "answer": result.answer,
                "model_turns": result.model_turns,
                "tool_attempts": result.tool_attempts,
            },
            "usage": result.usage,
            "started_at": result.started_at,
            "finished_at": result.finished_at,
            "elapsed_ms": result.elapsed_ms,
            "faults": result.faults,
            "steps": result.steps,
            "model_steps": result.model_steps,
            "stats": result.stats,
        }

    def _run_with_fault_plan(self, question: str) -> AgentResult:
        """在单次问答期间挂载故障钩子，并在结束时恢复原钩子。"""
        if self.fault_plan is None:
            return self._run(question, None)

        controller = FaultController(self.fault_plan)
        previous_hook = self.tool.fault_hook

        def hook(ctx):
            """先运行本次故障计划，再调用执行器原有的钩子。"""
            ctx = controller.executor_hook(ctx)
            return previous_hook(ctx) if previous_hook is not None else ctx

        self.tool.fault_hook = hook
        try:
            return self._run(question, controller)
        finally:
            self.tool.fault_hook = previous_hook

    def _run(self, question: str, controller: FaultController | None) -> AgentResult:
        """在单次问答内执行模型调用、工具恢复和轨迹记录。"""
        if not question.strip():
            raise ValueError("Question is empty")
        self.tool.reset_stats()
        messages, tool_schema = initial_request(question, self.tool)
        steps = []
        model_steps = []
        message_cursor = 0
        policy = RecoveryPolicy(self.strategy, max_retries=self.max_retries, max_repairs=self.max_repairs, local_retry=self.local_retry)

        def finish(status, answer, turns):
            """汇总答案、执行轨迹和本次运行的工具统计。"""
            faults = controller.snapshot() if controller is not None else None
            return AgentResult(
                status, answer, turns, steps, self.tool.stats_snapshot(), faults,
                self.strategy, len(steps), model_steps=model_steps,
            )

        has_result = False
        for turn in range(1, self.max_turns + 1):
            model_step = {
                "turn": turn,
                "messages": deepcopy(messages),
                "tool_messages": deepcopy([m for m in messages[message_cursor:] if m["role"] == "tool"]),
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            message_cursor = len(messages)
            model_steps.append(model_step)
            model_started = perf_counter()
            try:
                try:
                    reply = self.model(messages, tool_schema)
                finally:
                    model_step["finished_at"] = datetime.now(timezone.utc).isoformat()
                    model_step["elapsed_ms"] = round((perf_counter() - model_started) * 1000, 2)
            except ModelRequestError as exc:
                # 模型接口故障独立记录，保留此前的工具尝试和故障快照。
                model_step["error"] = str(exc)
                return finish("model_error", str(exc), turn)
            reply = deepcopy(reply)
            model_step["reply"] = reply
            calls = reply.get("tool_calls") or []
            content = reply.get("content")
            if not calls:
                if has_result and isinstance(content, str) and content.strip():
                    return finish("ok", content, turn)
                messages.append({"role": "assistant", "content": content or ""})
                messages.append({"role": "user", "content": "请先成功执行查询，再用结果回答。"})
                continue

            if controller and controller.plan.kind.startswith("model_"):
                model_step["before_simulation"] = deepcopy(reply)
                # 同一条错误调用供各策略使用，不向模型泄露原始 SQL 或并行备选调用。
                if controller.trigger_count < len(fault_sequence(controller.plan.kind)):
                    calls = calls[:1]
                reply["tool_calls"] = calls
                content = reply["content"] = None
            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            for index, call in enumerate(calls):
                previous = None
                source = "model"
                while True:
                    if len(steps) >= self.max_tool_calls:
                        return finish("tool_limit", "达到工具尝试上限，未取得最终答案。", turn)
                    step = {
                        "turn": turn, "call_id": call["id"], "attempt": len(steps) + 1,
                        "source": source,
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    }
                    started = perf_counter()
                    feedback, ok = execute_call(
                        self.tool, call, fault_controller=controller,
                        trace=step, previous_attempt=previous, resend=source == "resend",
                    )
                    step["finished_at"] = datetime.now(timezone.utc).isoformat()
                    step["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
                    error = json.loads(feedback) if not ok else {}
                    remaining = self.max_tool_calls - step["attempt"]
                    action = "accept" if ok else policy.decide(error, remaining)
                    steps.append({
                        **step, "feedback": feedback, "error_type": error.get("error_type"),
                        "action": action, "remaining_tools": remaining,
                    })
                    # 较早的成功不能让本次未恢复的错误被当作已完成。
                    has_result = ok
                    if action not in ("retry_same", "resend_original"):
                        break
                    source = "retry" if action == "retry_same" else "resend"
                    previous = step if source == "retry" else None

                if action == "stop":
                    kind = error.get("error_type")
                    if remaining == 0 and kind not in BLOCKED_ERRORS:
                        return finish("tool_limit", "达到工具尝试上限，未取得最终答案。", turn)
                    return finish("recovery_stopped", f"查询未能恢复：{kind}。", turn)

                if not ok and self.feedback == "plain":
                    feedback = str(error.get("detail") or error["error_type"])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})
                if action == "ask_model":
                    # 暂停同轮剩余查询，并回填每个调用 ID，让模型先处理当前错误。
                    for skipped in calls[index + 1:]:
                        messages.append({
                            "role": "tool", "tool_call_id": skipped["id"],
                            "content": '{"status":"skipped","reason":"等待修正前一次查询"}',
                        })
                    break

        return finish("turn_limit", "达到模型轮次上限，未取得最终答案。", self.max_turns)
