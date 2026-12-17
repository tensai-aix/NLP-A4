"""提供离线演示模型和 DeepSeek 聊天接口。"""

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEMO_QUESTION = "公司共有多少名员工？"


def local_deepseek_key():
    """从 Git 忽略的本地 .env 文件读取 DeepSeek 密钥。"""
    path = Path(__file__).resolve().parents[2] / ".env"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "DEEPSEEK_API_KEY":
            return value.strip().strip("\x22\x27") or None
    return None


class DemoModel:
    """用固定的对话流程演示一次查询修正。"""

    def __init__(self, start_with_error: bool = True):
        """普通演示先故意查错表，故障实验则从有效查询开始。"""
        self.start_with_error = start_with_error
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}

    def usage_snapshot(self):
        """与 ChatModel 同名的用量接口；离线替身不产生真实用量。"""
        return dict(self.usage)

    def __call__(self, messages, tools):
        """按预设顺序发起查询，并使用实际查询结果生成答案。"""
        self.usage["calls"] += 1
        results = [message for message in messages if message["role"] == "tool"]
        if results:
            feedback = json.loads(results[-1]["content"])
            if feedback["status"] == "ok":
                count = feedback["data"]["rows"][0][0]
                return {"content": f"公司共有 {count} 名员工。"}

        table = "employee" if self.start_with_error and not results else "employees"
        return {"tool_calls": [{
            "id": f"demo-{len(results) + 1}",
            "type": "function",
            "function": {
                "name": tools[0]["function"]["name"],
                "arguments": json.dumps({"sql": f"SELECT COUNT(*) FROM {table}"}),
            },
        }]}


class ModelRequestError(RuntimeError):
    """模型服务请求失败，或返回的响应不符合接口格式。"""


class BillingUnavailable(RuntimeError):
    """批次额度不足时退出，避免把接口拒绝计为答错。"""


class ChatModel:
    def __init__(self):
        """读取密钥和接口配置，默认连接 DeepSeek 官方接口。"""
        base_url = (os.getenv("A4_API_BASE") or "https://api.deepseek.com").rstrip("/")
        self.is_deepseek = urlsplit(base_url).hostname == "api.deepseek.com"
        self.model = os.getenv("A4_MODEL") or "deepseek-flash"
        self.key = os.getenv("A4_API_KEY")
        if self.is_deepseek:
            self.key = os.getenv("DEEPSEEK_API_KEY") or self.key or local_deepseek_key()
        if not self.key:
            raise KeyError("DEEPSEEK_API_KEY" if self.is_deepseek else "A4_API_KEY")
        self.url = base_url + "/chat/completions"
        # 可选：评测时固定采样随机性；不设置时请求体与原来完全一致。
        temperature = os.getenv("A4_TEMPERATURE")
        self.temperature = float(temperature) if temperature not in (None, "") else None
        # 累计用量，供评测器汇总；每个 trial 用独立 ChatModel 实例即可隔离。
        self.usage = {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0,
            "missing_usage_calls": 0,
            "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
            "missing_cache_usage_calls": 0,
        }

    def usage_snapshot(self):
        """返回当前累计用量的副本，避免评测器持有内部字典。"""
        return dict(self.usage)

    def __call__(self, messages, tools):
        """发送聊天请求，并从响应中提取文字和工具调用。"""
        body = {"model": self.model, "messages": messages, "tools": tools}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.is_deepseek:
            # 当前工具循环没有保存思考模式所需的推理历史，因此关闭思考模式。
            body["thinking"] = {"type": "disabled"}
        request = Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        self.usage["calls"] += 1
        if getattr(self, "before_request", None):
            self.before_request()
        self.usage["missing_usage_calls"] += 1
        self.usage["missing_cache_usage_calls"] += 1
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
        except HTTPError as exc:
            if exc.code == 402 and getattr(self, "batch_stop", None) is not None:
                self.batch_stop.set()
                raise BillingUnavailable("模型接口返回 HTTP 402") from exc
            raise ModelRequestError(f"模型接口返回 HTTP {exc.code}") from exc
        except (URLError, TimeoutError) as exc:
            raise ModelRequestError("模型接口连接失败或超时。") from exc
        except (UnicodeError, ValueError) as exc:
            raise ModelRequestError("模型接口未返回有效 JSON。") from exc
        if not isinstance(payload, dict):
            raise ModelRequestError("模型接口响应格式异常。")
        # 兼容接口的用量字段可能不完整，缺失时保留计数，避免把未知成本当作零。
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        counts = {}
        for target, names in (
            ("prompt_tokens", ("prompt_tokens", "input_tokens")),
            ("completion_tokens", ("completion_tokens", "output_tokens")),
            ("total_tokens", ("total_tokens",)),
        ):
            for name in names:
                value = usage.get(name)
                if type(value) is int and value >= 0:
                    counts[target] = value
                    break
        if {"prompt_tokens", "completion_tokens"} <= counts.keys():
            self.usage["missing_usage_calls"] -= 1
            counts.setdefault("total_tokens", counts["prompt_tokens"] + counts["completion_tokens"])
        cached = usage.get("prompt_cache_hit_tokens")
        uncached = usage.get("prompt_cache_miss_tokens")
        if (type(cached) is int and cached >= 0 and type(uncached) is int and uncached >= 0
                and cached + uncached == counts.get("prompt_tokens")):
            self.usage["missing_cache_usage_calls"] -= 1
            self.usage["prompt_cache_hit_tokens"] += cached
            self.usage["prompt_cache_miss_tokens"] += uncached
        for target, value in counts.items():
            self.usage[target] += value
        try:
            message = payload["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                raise TypeError("tool_calls must be a list")
            for call in calls:
                if not isinstance(call["id"], str) or not isinstance(call["function"], dict):
                    raise TypeError("invalid tool call")
            return {"content": message.get("content"), "tool_calls": calls}
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelRequestError("模型接口响应格式异常。") from exc
