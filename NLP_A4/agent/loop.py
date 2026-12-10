"""管理模型与 SQL 工具之间的交互，并限制模型调用轮次。"""

import json
from dataclasses import dataclass
from typing import Callable

from sql_query_executor import SQLQueryExecutor, openai_tool_schema

from .faults import FaultController, FaultPlan
from .prompts import system_prompt
from .recovery import BLOCKED_ERRORS, RecoveryPolicy
from .tools import execute_call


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


class MinimalAgent:
    def __init__(
        self, model: Callable, tool: SQLQueryExecutor, max_turns: int = 5,
        *, fault_plan: FaultPlan | None = None, strategy: str = "typed",
        max_tool_calls: int = 4,
    ):
        """保存模型、执行器、故障计划及两类调用预算。"""
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        RecoveryPolicy(strategy)
        self.model = model
        self.tool = tool
        self.max_turns = max_turns
        self.fault_plan = fault_plan
        self.strategy = strategy
        self.max_tool_calls = max_tool_calls

    def run(self, question: str) -> AgentResult:
        """处理一个问题，直至得到答案或耗尽模型调用轮次。"""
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
        messages = [
            {"role": "system", "content": system_prompt(self.tool.schema_context())},
            {"role": "user", "content": question},
        ]
        steps = []
        policy = RecoveryPolicy(self.strategy)
        tool_schema = [openai_tool_schema()]

        def finish(status, answer, turns):
            """汇总答案、执行轨迹和本次运行的工具统计。"""
            faults = controller.snapshot() if controller is not None else None
            return AgentResult(
                status, answer, turns, steps, self.tool.stats_snapshot(), faults,
                self.strategy, len(steps),
            )

        has_result = False
        for turn in range(1, self.max_turns + 1):
            reply = self.model(messages, tool_schema)
            calls = reply.get("tool_calls") or []
            content = reply.get("content")
            if not calls:
                if has_result and isinstance(content, str) and content.strip():
                    return finish("ok", content, turn)
                messages.append({"role": "assistant", "content": content or ""})
                messages.append({"role": "user", "content": "请先成功执行查询，再用结果回答。"})
                continue

            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            for index, call in enumerate(calls):
                previous = None
                while True:
                    if len(steps) >= self.max_tool_calls:
                        return finish("tool_limit", "达到工具尝试上限，未取得最终答案。", turn)
                    step = {
                        "turn": turn, "call_id": call["id"], "attempt": len(steps) + 1,
                        "source": "model" if previous is None else "retry",
                    }
                    feedback, ok = execute_call(
                        self.tool, call, fault_controller=controller,
                        trace=step, previous_attempt=previous,
                    )
                    error = json.loads(feedback) if not ok else {}
                    remaining = self.max_tool_calls - step["attempt"]
                    action = "accept" if ok else policy.decide(error, remaining)
                    steps.append({
                        **step, "feedback": feedback, "error_type": error.get("error_type"),
                        "action": action, "remaining_tools": remaining,
                    })
                    # 较早的成功不能让本次未恢复的错误被当作已完成。
                    has_result = ok
                    if action != "retry_same":
                        break
                    previous = step

                if action == "stop":
                    kind = error.get("error_type")
                    if remaining == 0 and kind not in BLOCKED_ERRORS:
                        return finish("tool_limit", "达到工具尝试上限，未取得最终答案。", turn)
                    return finish("recovery_stopped", f"查询未能恢复：{kind}。", turn)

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
