"""离线脚本替身模型：让评测器在无 API key、不花钱时跑通全链路。

它不是真模型，只按题库的 reference_sql 发工具调用、拿到成功结果后回吐 rows。
用于验证「批量运行 → 判分 → 汇总 → 日志」四段流程的正确性，**结果不能当实验结论**。

行为规则（对齐 DemoModel）：
- 收到工具反馈且 status=ok  -> 输出 {"rows": [...]} 作为最终答案；
- 否则（含首次、超时、限流、非法参数）-> 发起工具调用，sql 用本 case 的 reference_sql。
  typed/bounded 在参数错后会 ask_model，于是替身重发正确 SQL，模拟"模型自我修正"；
  retry 不调用模型、原样重放失败参数，因此会一直失败，符合预期对照。
"""

from __future__ import annotations

import json

from sql_query_executor import openai_tool_schema


class ScriptedModel:
    """按题目固定脚本行动的替身，接口与 ChatModel / DemoModel 一致。"""

    def __init__(self, case: dict):
        self.case = case
        self.sql = case["reference_sql"]
        self.usage = {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0,
        }

    def usage_snapshot(self):
        return dict(self.usage)

    def __call__(self, messages, tools):
        self.usage["calls"] += 1
        tool_name = tools[0]["function"]["name"] if tools else "execute_sql_query"

        # 找最后一条工具反馈；成功则据此输出标准答案格式。
        last_tool = None
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                last_tool = msg
                break
        if last_tool is not None:
            try:
                feedback = json.loads(last_tool.get("content", ""))
            except (ValueError, TypeError):
                feedback = {}
            if feedback.get("status") == "ok":
                rows = (feedback.get("data") or {}).get("rows", [])
                return {"content": json.dumps({"rows": rows}, ensure_ascii=False)}

        # 首次或出错后：发起（或重新发起）正确的工具调用。
        call = {
            "id": f"scripted-{self.usage['calls']}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps({"sql": self.sql}, ensure_ascii=False),
            },
        }
        return {"tool_calls": [call]}


def make_model(mode: str, case: dict | None = None):
    """工厂：scripted 用替身；live 用真实 ChatModel（需要配置 .env）。"""
    if mode == "scripted":
        return ScriptedModel(case)
    if mode == "live":
        from NLP_A4.agent.model import ChatModel
        return ChatModel()
    raise ValueError(f"未知模式：{mode}（只允许 scripted / live）")
