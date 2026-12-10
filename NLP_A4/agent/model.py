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

    def __call__(self, messages, tools):
        """按预设顺序发起查询，并使用实际查询结果生成答案。"""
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

    def __call__(self, messages, tools):
        """发送聊天请求，并从响应中提取文字和工具调用。"""
        body = {"model": self.model, "messages": messages, "tools": tools}
        if self.is_deepseek:
            # 当前工具循环没有保存思考模式所需的推理历史，因此关闭思考模式。
            body["thinking"] = {"type": "disabled"}
        request = Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Model API connection failed or timed out") from exc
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
            raise RuntimeError("Unexpected model API response format") from exc
