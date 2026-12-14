"""保存一条首轮模型响应，在同题的各个对照组中重放。"""

import json
from copy import deepcopy
from hashlib import sha256
from time import perf_counter

from NLP_A4.agent.loop import initial_request
from NLP_A4.agent.model import ModelRequestError
from NLP_A4.agent.tools import execute_call


def capture_first_call(model, executor, question: str) -> dict:
    """固定首轮响应，并独立校验首条 SQL 是否可执行。"""
    messages, tools = initial_request(question, executor)
    started = perf_counter()
    try:
        reply = model(messages, tools)
    except ModelRequestError as exc:
        return {"error": str(exc), "usage": model.usage_snapshot(), "initial_status": "model_error",
                "elapsed_ms": (perf_counter() - started) * 1000}
    elapsed_ms = (perf_counter() - started) * 1000

    calls = reply.get("tool_calls") or []
    status = "no_tool_call"
    if len(calls) == 1:
        feedback, ok = execute_call(executor, calls[0])
        status = "valid" if ok else json.loads(feedback)["error_type"]
    elif calls:
        status = "multiple_tool_calls"
    return {
        "reply": reply,
        "usage": model.usage_snapshot(),
        "initial_status": status,
        "elapsed_ms": elapsed_ms,
        "response_sha256": sha256(json.dumps(reply, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
    }


class PairedModel:
    """重放共享首轮响应，后续请求使用本组自己的模型实例。"""

    def __init__(self, model, first_call: dict):
        """保存对照组的共享首轮和实际模型。"""
        self.model_client = model
        self.model = getattr(model, "model", type(model).__name__)
        self.temperature = getattr(model, "temperature", None)
        self.first_call = first_call
        self.used_first_call = False

    def __call__(self, messages, tools):
        """首次返回相同响应，随后走正常模型接口。"""
        if self.used_first_call:
            return self.model_client(messages, tools)
        self.used_first_call = True
        if "error" in self.first_call:
            raise ModelRequestError(self.first_call["error"])
        reply = deepcopy(self.first_call["reply"])
        # 离线替身的调用 ID 从 1 开始，避免与后续调用冲突。
        for call in reply.get("tool_calls") or []:
            if call.get("id", "").startswith("scripted-"):
                call["id"] = f"paired-{call['id']}"
        return reply

    def usage_snapshot(self) -> dict:
        """各策略的用量包含首轮，共享请求在真实开销中另算一次。"""
        usage = self.model_client.usage_snapshot()
        if self.used_first_call:
            for key, value in self.first_call["usage"].items():
                usage[key] = usage.get(key, 0) + value
        return usage

    def continuation_usage(self) -> dict:
        """返回由本组实际发送的后续请求用量。"""
        return self.model_client.usage_snapshot()
