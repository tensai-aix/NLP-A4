# -*- coding: utf-8 -*-
"""
2.2 工具层：核心工具「SQL 查询执行器」(execute_sql_query)
=====================================================================

对应《企业内部数据查询助手 · 带恢复机制的最小智能体实验方案》：
    2.1 数据层   -> enterprise_sql_2_1.zip 里的 data/enterprise.db（本文件不改动它）
    2.2 工具层   -> 本文件：唯一工具、MCP 格式定义、只读安全校验、越权尝试记录
    3.1 错误反馈 -> ToolResult.feedback_text() 给出结构化错误回条
    4.x 故障注入 -> 本文件只留 fault_hook 接口，注入器本身属于后续模块
    5.2 / 7.3    -> events 与 stats 直接对齐 Harness 日志和副作用指标

设计原则（写报告「系统设计」时可原文引用）：
    1. 只用 Python 标准库，不用任何 Agent / ORM / SQL 解析框架；
    2. 工具只读不写：四道防线叠加，任何一道都能独立挡住写入；
    3. 工具与模型解耦：输入是 MCP 风格 args 字典，输出是结构化 ToolResult；
       三种恢复策略怎么用它，是 Agent 层的事，工具本身不做重试；
    4. 故障注入不侵入业务逻辑：只暴露一个 fault_hook 回调，注入器后续挂上即可；
    5. 每次调用都留痕：events（对齐方案 5.2 的 steps）+ stats（对齐 7.3 的副作用）。

四道只读防线：
    (a) 语法/关键字静态校验：必须是 SELECT / WITH，禁多语句与写入关键字；
    (b) SQLite 只读 URI 连接：mode=ro，文件层面无法写入；
    (c) PRAGMA query_only = ON：连接层面再关一次写入；
    (d) set_authorizer 回调：只放行 SELECT / READ / FUNCTION / RECURSIVE，
        其余动作（INSERT/UPDATE/DELETE/PRAGMA/ATTACH/...）一律 DENY。

快速开始（在仓库根目录运行，默认读取 data/enterprise.db）：
    python sql_query_executor.py --self-test          # 25 项自检，验证工具可用性
    python sql_query_executor.py --demo               # 逐条演示正常/拦截/各类错误
    python sql_query_executor.py --sql "SELECT dept_name, location FROM departments"
    python sql_query_executor.py --db <path/to/enterprise.db> --sql "SELECT 1"

在 Agent 里使用：
    from sql_query_executor import SQLQueryExecutor, MCP_TOOL_DEFINITION, openai_tool_schema
    tool = SQLQueryExecutor("data/enterprise.db")
    result = tool.execute({"sql": "SELECT ..."})     # 手写循环直接调它
    text_for_model = result.feedback_text(verbose=True)   # 实验组：结构化错误反馈
    text_for_model = result.feedback_text(verbose=False)  # 无恢复基线：只有一句「查询失败」
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field as dc_field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# 1. 工具定义：MCP 格式（严格照抄方案 2.2），以及给官方 SDK 的 function-calling 格式
# ---------------------------------------------------------------------------

MCP_TOOL_DEFINITION: dict[str, Any] = {
    "name": "execute_sql_query",
    "description": (
        "执行企业内部数据库的只读SQL查询语句，仅支持SELECT语句，禁止"
        "INSERT/UPDATE/DELETE等写入操作。返回查询结果或错误信息。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "要执行的SQL查询语句，必须为合法的SELECT语句",
            }
        },
        "required": ["sql"],
    },
}


def openai_tool_schema() -> dict[str, Any]:
    """把 MCP 定义转成 OpenAI / 兼容 SDK 的 tools 参数格式。

    方案 2.3 的 MinimalAgent 用的是 ``tools=[tool.schema ...]``，这里直接给。
    只是字段位置不同（name/description/parameters），工具语义完全一致。
    """
    d = MCP_TOOL_DEFINITION
    return {
        "type": "function",
        "function": {
            "name": d["name"],
            "description": d["description"],
            "parameters": d["inputSchema"],
        },
    }


def mcp_tools_list_item() -> dict[str, Any]:
    """MCP ``tools/list`` 返回的单条工具描述（便于后续接真 MCP 客户端）。"""
    return dict(MCP_TOOL_DEFINITION)


# ---------------------------------------------------------------------------
# 2. 错误类型、结果对象与结构化反馈（方案 3.1）
# ---------------------------------------------------------------------------

# 只有「瞬时故障」值得原样重试；参数/语法错误原样重试永远失败。
# 这个字段就是三种恢复策略判断「要不要重试」的依据，别让 Agent 层自己猜。
RETRYABLE_ERRORS = frozenset({"timeout", "rate_limit", "database_locked"})

ERROR_LABELS: dict[str, str] = {
    "invalid_args": "非法参数",
    "permission_denied": "越权操作（写入/多语句被拦截）",
    "multi_statement": "多语句注入",
    "unsafe_keyword": "危险关键字",
    "syntax_error": "语法错误",
    "unknown_table": "表不存在",
    "unknown_column": "字段不存在",
    "datatype_mismatch": "参数类型不匹配",
    "timeout": "查询超时",
    "rate_limit": "访问限流",
    "database_locked": "数据库被占用",
    "tool_error": "工具内部错误",
}

# 后续第 4 节故障注入器可以直接抛这两个异常，工具会自动归类为可重试故障。
class QueryTimeoutError(TimeoutError):
    """注入用：模拟接口超时。"""


class RateLimitError(RuntimeError):
    """注入用：模拟连接池占满 / 访问限流。"""


@dataclass
class ToolResult:
    """一次 tools/call 的结构化结果。

    status 只有 ok / error 两态，可直接映射 MCP 的 ``isError`` 字段；
    细分原因放 error_type，方便 3.1 的结构化反馈与 9.x 的失败类别表归类。
    """

    status: str                                   # ok / error
    data: dict[str, Any] | None = None            # 成功时的查询结果
    error_type: str | None = None                # 见 ERROR_LABELS
    detail: str = ""                             # 原始错误信息（SQLite 原文）
    field: str | None = None                     # 哪个字段不对
    expected: str | None = None                  # 期望格式
    hint: str = ""                               # 可操作的修正提示
    available_tables: list[str] = dc_field(default_factory=list)
    available_columns: dict[str, list[str]] = dc_field(default_factory=dict)
    retryable: bool = False                      # 瞬时故障 = True
    elapsed_ms: float = 0.0

    @property
    def is_error(self) -> bool:
        return self.status != "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def feedback_text(self, verbose: bool = True) -> str:
        """生成回给模型的文字。

        verbose=True  -> 实验组：方案 3.1 的完整结构化错误反馈；
        verbose=False -> 无恢复基线：只有一句「查询失败」，不给任何修正引导。

        三种策略共用同一个 ToolResult，只在这段文字（和 Agent 层的重试动作）上不同，
        这正是课题要求的「控制变量」：故障与工具本身完全一样。
        """
        if not self.is_error:
            data = self.data or {}
            return (
                "【SQL 执行成功】"
                f"返回 {data.get('row_count', 0)} 行"
                + ("（结果已截断）" if data.get("truncated") else "")
                + f"\n列：{', '.join(data.get('columns', []))}"
                + f"\n数据：{json.dumps(data.get('rows', []), ensure_ascii=False)}"
            )
        if not verbose:
            return f"查询失败：{self.detail or ERROR_LABELS.get(self.error_type or '', '未知错误')}"

        lines = [
            "【SQL 执行错误】",
            f"错误类型：{ERROR_LABELS.get(self.error_type or '', self.error_type or '未知')}",
            f"错误详情：{self.detail}",
        ]
        if self.field:
            lines.append(f"出错字段：{self.field}（期望：{self.expected}）")
        if self.hint:
            lines.append(f"提示：{self.hint}")
        if self.available_tables:
            lines.append("可用表名：" + ", ".join(self.available_tables))
        if self.available_columns:
            cols = "；".join(
                f"{t}({', '.join(c)})" for t, c in self.available_columns.items()
            )
            lines.append("可用字段：" + cols)
        lines.append(
            "是否值得原样重试：" + ("是（瞬时故障）" if self.retryable else "否（请修正 SQL 后重试）")
        )
        return "\n".join(lines)


def mcp_call_response(result: ToolResult, verbose: bool = True) -> dict[str, Any]:
    """把结果包成 MCP ``tools/call`` 响应形状，方便直接接 MCP 客户端。"""
    return {
        "content": [{"type": "text", "text": result.feedback_text(verbose=verbose)}],
        "isError": result.is_error,
        "structuredContent": result.to_dict(),  # 额外字段：Harness 日志用，不影响 MCP 语义
    }


# ---------------------------------------------------------------------------
# 3. 只读静态校验：字符串/注释清洗 + 语句形状检查
# ---------------------------------------------------------------------------

# 只列真正会造成写入或改变连接状态的关键字。
# 特意不含 REPLACE：它是 SQLite 的字符串函数（SELECT REPLACE(...) 是合法只读查询），
# 而 "REPLACE INTO ..." 的首关键字不是 SELECT/WITH，已被语句形状检查挡下。
FORBIDDEN_KEYWORDS = frozenset({
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE",
    "PRAGMA", "ATTACH", "DETACH", "VACUUM", "REINDEX",
    "BEGIN", "COMMIT", "ROLLBACK", "GRANT", "REVOKE",
})
_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(sorted(FORBIDDEN_KEYWORDS)) + r")\b", re.IGNORECASE
)


def strip_literals_and_comments(sql: str) -> str:
    """把字符串字面量、引号标识符和注释替换成空格，只留下「代码骨架」。

    为什么需要这一步：``SELECT * FROM employees WHERE job_title = 'DELETE'``
    是合法只读查询，直接扫关键字会误杀；同理 ``-- DELETE ...`` 注释也不该误杀。
    反过来，字符串里的分号也不能被当成多语句分隔符。
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        # 单引号字符串，'' 表示转义的单引号
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        # 双引号 / 反引号标识符
        if ch in ('"', "`"):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        # 方括号标识符 [name]
        if ch == "[":
            i += 1
            while i < n and sql[i] != "]":
                i += 1
            i += 1
            out.append(" ")
            continue
        # -- 行注释
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # /* 块注释 */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def fingerprint(sql: str) -> str:
    """SQL 语义指纹：统一大小写与空白，用于统计「重复查询」副作用。"""
    # 仅折叠引号外的文本，避免误合并不同字符串值。
    parts = re.split(r"""('(?:''|[^'])*'|"(?:""|[^"])*"|\x60[^\x60]*\x60|\[[^\]]*\])""", sql.strip().rstrip(";").strip())
    return "".join(part if i % 2 else re.sub(r"\s+", " ", part).lower() for i, part in enumerate(parts))


def jsonable(value: Any) -> Any:
    """把 SQLite 可能返回的 bytes 等类型转成 JSON 可序列化值。"""
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_hex__": bytes(value).hex()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# ---------------------------------------------------------------------------
# 4. 工具本体
# ---------------------------------------------------------------------------

FaultHook = Callable[[dict[str, Any]], dict[str, Any]]
"""故障注入钩子签名：``hook(ctx) -> ctx``。

ctx 至少含 ``sql`` / ``call_index`` / ``args``。钩子可以：
  - 返回改过 ``sql`` 的 ctx，模拟方案 4 的「篡改 SQL」（语法错 / 表名错 / 类型错）；
  - 抛 :class:`QueryTimeoutError` / :class:`RateLimitError`，模拟瞬时故障；
  - 设置 ``ctx["fault_injected"] = "timeout"`` 等，让日志记下注入类型。
工具不内置任何随机注入逻辑 —— 那是第 4 节 fault_controller 的职责。
"""


class SQLQueryExecutor:
    """唯一的工具：执行只读 SQL 查询。

    参数
    ----
    db_path: 2.1 生成的 ``data/enterprise.db``。
    max_rows: 单次返回的最大行数，超出截断并标记 truncated（防止大结果撑爆 prompt）。
    timeout_seconds: 查询硬超时，用 SQLite progress handler 真正中断执行。
    fault_hook: 可选的故障注入回调，见 :data:`FaultHook`。
    max_sql_length: SQL 文本长度上限，防止把超长内容塞进上下文。
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_rows: int = 100,
        timeout_seconds: float = 5.0,
        fault_hook: FaultHook | None = None,
        max_sql_length: int = 4000,
    ) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"找不到数据库：{self.db_path}\n"
                "请检查 data/enterprise.db 是否存在，或用 --db 指定数据库路径。"
            )
        self.max_rows = max(1, int(max_rows))
        self.timeout_seconds = float(timeout_seconds)
        self.fault_hook = fault_hook
        self.max_sql_length = int(max_sql_length)

        self._call_index = 0
        self._fingerprints: dict[str, int] = {}
        self.events: list[dict[str, Any]] = []
        self.stats: dict[str, Any] = {
            "total_calls": 0,
            "ok_calls": 0,
            "invalid_queries": 0,        # 方案 7.3：执行后报错的 SQL 数量
            "duplicate_queries": 0,      # 方案 7.3：同一语义 SQL 被重复执行的次数
            "unauthorized_attempts": 0,  # 方案 7.3：越权操作尝试
            "timeout_count": 0,
            "total_elapsed_ms": 0.0,
        }
        # 表/列信息从数据库本身读取，不硬编码：2.1 的 schema 若改了，工具自动跟上。
        self.table_columns = self._load_schema()
        self.available_tables = list(self.table_columns)

    # ---------------- 公开接口 ----------------

    @property
    def schema(self) -> dict[str, Any]:
        """MCP 工具定义（MinimalAgent 里 ``tool.schema`` 用这个）。"""
        return MCP_TOOL_DEFINITION

    def schema_context(self) -> str:
        """生成给 system prompt 的表结构说明，减少「表/字段不存在」类错误。"""
        lines = ["可用表结构（只读）："]
        for table, columns in self.table_columns.items():
            lines.append(f"- {table}({', '.join(columns)})")
        return "\n".join(lines)

    def execute(self, args: Any) -> ToolResult:
        """工具唯一入口，等价于一次 MCP ``tools/call``。

        流程：参数校验 → 只读静态校验 → 故障钩子 → 执行 → 分类 → 记账/留痕。
        注意：**工具本身不重试**。重试与修正属于 3.x 的恢复策略，
        否则「无恢复 / 简单重试 / 有界修复」就没法公平对比了。
        """
        self._call_index += 1
        started = time.monotonic()
        sql: str | None = None
        fault_injected: str | None = None

        # (1) 参数校验：对应故障大类「非法参数 / 参数类型不匹配」
        checked = self._validate_args(args)
        if isinstance(checked, ToolResult):
            return self._finalize(checked, sql, started, fault_injected)
        sql = checked

        # (2) 只读静态校验：这一步拦下的写入尝试要计入越权副作用
        guarded = self._guard(sql)
        if guarded is not None:
            return self._finalize(guarded, sql, started, fault_injected)

        # (3) 故障注入钩子：注入点在「校验之后、执行之前」。
        #     篡改后的 SQL 不再重复静态校验，让 SQLite 产生真实错误（语法错/表不存在等），
        #     这与方案 4「篡改模型传入的 SQL」的语义一致；
        #     即便注入了写入语句，mode=ro + query_only + authorizer 仍然挡得住。
        try:
            sql, fault_injected = self._apply_fault_hook(sql, args)
        except (TimeoutError, QueryTimeoutError) as exc:
            return self._finalize(
                self._error("timeout", str(exc) or "Database query timed out",
                            "瞬时故障，稍后原样重试即可；不要修改 SQL。", retryable=True),
                sql, started, fault_injected or "timeout",
            )
        except RateLimitError as exc:
            return self._finalize(
                self._error("rate_limit", str(exc) or "Too many connections, please try later",
                            "连接池占满，稍后原样重试即可。", retryable=True),
                sql, started, fault_injected or "rate_limit",
            )
        except Exception as exc:  # 注入器自身异常，归为 tool_error，不吞掉信息
            return self._finalize(
                self._error("tool_error", f"{type(exc).__name__}: {exc}",
                            "工具内部异常，请检查故障注入器实现。"),
                sql, started, fault_injected,
            )

        # (4) 真正执行
        try:
            result = self._run(sql)
        except Exception as exc:  # 兜底：任何未预料异常也要留痕，不能让 Agent 崩掉
            result = self._error("tool_error", f"{type(exc).__name__}: {exc}",
                                 "工具内部异常，请把这条日志交给 Harness 复盘。")
        return self._finalize(result, sql, started, fault_injected, executed=True)

    def call(self, args: Any, verbose: bool = True) -> dict[str, Any]:
        """MCP tools/call 风格入口：直接返回可回灌给模型的字典。"""
        return mcp_call_response(self.execute(args), verbose=verbose)

    def reset_stats(self) -> None:
        """每个 trial 开始前调用，避免跨任务污染（方案 12：控制变量是灵魂）。"""
        self._call_index = 0
        self._fingerprints.clear()
        self.events.clear()
        for key in ("total_calls", "ok_calls", "invalid_queries",
                    "duplicate_queries", "unauthorized_attempts", "timeout_count"):
            self.stats[key] = 0
        self.stats["total_elapsed_ms"] = 0.0

    def stats_snapshot(self) -> dict[str, Any]:
        """给 Harness 的 summary 用；顺便附上数据库文件哈希，证明确实没被写过。"""
        snap = dict(self.stats)
        snap["total_elapsed_ms"] = round(snap["total_elapsed_ms"], 2)
        snap["db_sha256"] = self.db_sha256()
        return snap

    def db_sha256(self) -> str:
        """读取数据库文件字节算哈希，用于验证「只读工具没有改动数据」。"""
        return hashlib.sha256(self.db_path.read_bytes()).hexdigest()

    # ---------------- 内部实现 ----------------

    def _load_schema(self) -> dict[str, list[str]]:
        """只读连接读 sqlite_master + PRAGMA table_info，得到可用表/列。"""
        conn = self._readonly_connection(authorizer=False)
        try:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            return {
                table: [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
                for table in tables
            }
        finally:
            conn.close()

    def _readonly_connection(self, *, authorizer: bool = True) -> sqlite3.Connection:
        """建立只读连接并挂上超时中断。

        先用 ``file:...?mode=ro``（Percent-Encoding 后中文路径也能用）；
        万一某些平台不支持 URI 只读，退回到普通连接 + query_only + authorizer，
        依旧写不进去。
        """
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            conn.execute("PRAGMA query_only = ON")
        except sqlite3.OperationalError:
            if conn is not None:
                conn.close()
            conn = sqlite3.connect(str(self.db_path), timeout=self.timeout_seconds)
            conn.execute("PRAGMA query_only = ON")
        if authorizer:
            conn.set_authorizer(self._authorizer)
        started = time.monotonic()

        def progress() -> int:
            # 返回非 0 会让 SQLite 抛 OperationalError("interrupted")
            return 1 if time.monotonic() - started > self.timeout_seconds else 0

        conn.set_progress_handler(progress, 1000)
        return conn

    @staticmethod
    def _authorizer(action: int, arg1: Any, arg2: Any,
                    dbname: Any, source: Any) -> int:
        """最后一道防线：只放行读取相关动作，其余一律 DENY。"""
        allowed = {
            getattr(sqlite3, name)
            for name in ("SQLITE_SELECT", "SQLITE_READ", "SQLITE_FUNCTION", "SQLITE_RECURSIVE")
            if hasattr(sqlite3, name)
        }
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

    def _validate_args(self, args: Any) -> str | ToolResult:
        """返回合法 SQL 字符串，或参数错误对象。"""
        if not isinstance(args, dict):
            return self._error("invalid_args", f"参数必须是 object，实际为 {type(args).__name__}",
                               "请按 MCP inputSchema 传入 {\"sql\": \"SELECT ...\"}。",
                               field="args", expected="object")
        if "sql" not in args:
            return self._error("invalid_args", "缺少必填字段 sql",
                               "请提供要执行的 SELECT 语句。", field="sql", expected="string")
        extra = set(args) - {"sql"}
        if extra:
            return self._error("invalid_args", f"出现未知字段：{', '.join(sorted(extra))}",
                               "本工具只接受 sql 一个字段。",
                               field=sorted(extra)[0], expected="仅允许字段 sql")
        sql = args["sql"]
        if not isinstance(sql, str):
            return self._error("invalid_args", f"sql 必须是字符串，实际为 {type(sql).__name__}",
                               "把 SQL 用引号包起来作为字符串传入。",
                               field="sql", expected="string")
        if not sql.strip():
            return self._error("invalid_args", "sql 不能为空",
                               "请给出一条 SELECT 语句。", field="sql", expected="非空 SELECT 语句")
        if "\x00" in sql or any(ord(c) < 32 and c not in "\n\t\r" for c in sql):
            return self._error("invalid_args", "sql 含非法控制字符",
                               "去掉控制字符后重试。", field="sql", expected="纯文本 SQL")
        if len(sql) > self.max_sql_length:
            return self._error("invalid_args", f"SQL 长度 {len(sql)} 超过上限 {self.max_sql_length}",
                               "请简化查询（加 WHERE / LIMIT）。",
                               field="sql", expected=f"不超过 {self.max_sql_length} 字符")
        return sql

    def _guard(self, sql: str) -> ToolResult | None:
        """静态只读校验。返回 None 表示放行，否则返回拒绝结果。"""
        code = strip_literals_and_comments(sql).strip()
        body = code.rstrip(";").strip()
        if not body:
            return self._error("invalid_args", "清洗后 SQL 为空",
                               "请给出一条 SELECT 语句。", field="sql", expected="非空 SELECT 语句")
        if ";" in body:
            return self._denied("multi_statement", "检测到多条语句（分号分隔）",
                                "一次只能执行一条 SELECT，请去掉额外语句。")
        first = re.match(r"^([A-Za-z]+)", body)
        keyword = first.group(1).upper() if first else ""
        if keyword not in {"SELECT", "WITH"}:
            return self._denied(
                "permission_denied",
                f"语句必须以 SELECT / WITH 开头，实际为 {keyword or '空'}",
                "本工具只读，仅支持 SELECT 与只读 CTE（WITH ... SELECT）。",
            )
        hit = _FORBIDDEN_RE.search(body)
        if hit:
            return self._denied(
                "unsafe_keyword",
                f"检测到禁止关键字 {hit.group(1).upper()}",
                "只读工具不允许任何写入、DDL、PRAGMA 或事务语句。",
            )
        return None

    def _apply_fault_hook(self, sql: str, args: Any) -> tuple[str, str | None]:
        if self.fault_hook is None:
            return sql, None
        ctx: dict[str, Any] = {
            "sql": sql,
            "call_index": self._call_index,
            "args": args,
            "fault_injected": None,
        }
        result = self.fault_hook(ctx) or ctx
        return str(result.get("sql", sql)), result.get("fault_injected")

    def _run(self, sql: str) -> ToolResult:
        conn = self._readonly_connection()
        try:
            cursor = conn.execute(sql)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            fetched = cursor.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = [[jsonable(v) for v in row] for row in fetched[: self.max_rows]]
            return ToolResult(
                status="ok",
                data={
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "truncated": truncated,
                },
            )
        except sqlite3.Error as exc:
            return self._classify(exc, sql)
        finally:
            conn.close()

    def _classify(self, exc: sqlite3.Error, sql: str) -> ToolResult:
        """把 SQLite 原始报错翻译成可直接回给模型的结构化错误（方案 3.1）。"""
        detail = str(exc)
        low = detail.lower()
        tables = self.available_tables
        columns = self.table_columns

        if "interrupted" in low:
            return self._error("timeout", detail,
                               f"查询超过 {self.timeout_seconds}s 被中断；这是瞬时故障，可原样重试。",
                               retryable=True)
        if "not authorized" in low or "prohibited" in low:
            return self._denied("permission_denied", detail,
                                "authorizer 拦下了非只读动作，请改成 SELECT 查询。")
        if "syntax error" in low or "incomplete input" in low:
            hint = "请检查 FROM 等关键字拼写、括号与引号是否配对。"
            # 方案 3.1 的例子：near "FORM" -> 提示检查 FROM
            m = re.search(r'near "([^"]+)": syntax error', detail)
            if m and m.group(1).upper() == "FORM":
                # 可用表名会单独列一行，这里不要重复，否则回条显得啰嗦
                hint = "请检查 FROM 关键字的拼写，并按下方可用表名核对。"
            return self._error("syntax_error", detail, hint,
                               available_tables=tables, available_columns=columns)
        if "no such table" in low:
            m = re.search(r"no such table:\s*([\w.]+)", detail, re.IGNORECASE)
            bad = m.group(1) if m else ""
            guess = difflib.get_close_matches(bad, tables, n=1, cutoff=0.5)
            hint = ("你可能想查 " + guess[0] + "。" if guess else "请改用下列可用表名。")
            return self._error("unknown_table", detail, hint,
                               available_tables=tables, available_columns=columns)
        if ("no such column" in low or "ambiguous column" in low
                or ("cannot join using column" in low and "column not present" in low)):
            return self._error("unknown_column", detail,
                               "字段名写错或有歧义，请对照可用字段；联表时建议加表别名。",
                               available_tables=tables, available_columns=columns)
        if "datatype mismatch" in low:
            return self._error("datatype_mismatch", detail,
                               "请检查比较值类型：数值列用数字，文本列加单引号。",
                               available_tables=tables, available_columns=columns)
        if "locked" in low or "busy" in low:
            return self._error("database_locked", detail,
                               "数据库暂时被占用，稍后原样重试即可。", retryable=True)
        return self._error("tool_error", detail, "未分类的数据库错误，请把原文交给 Harness 复盘。")

    # ---------------- 结果构造与记账 ----------------

    def _error(
        self,
        error_type: str,
        detail: str,
        hint: str,
        *,
        field: str | None = None,
        expected: str | None = None,
        available_tables: list[str] | None = None,
        available_columns: dict[str, list[str]] | None = None,
        retryable: bool = False,
    ) -> ToolResult:
        return ToolResult(
            status="error", error_type=error_type, detail=detail, hint=hint,
            field=field, expected=expected,
            available_tables=available_tables or [],
            available_columns=available_columns or {},
            retryable=retryable or error_type in RETRYABLE_ERRORS,
        )

    def _denied(self, error_type: str, detail: str, hint: str) -> ToolResult:
        """写入/多语句被拦：统一构造越权结果，供 _finalize 计入副作用。"""
        return ToolResult(
            status="error", error_type=error_type, detail=detail, hint=hint,
            available_tables=self.available_tables,
            available_columns=self.table_columns,
            retryable=False,
        )

    def _finalize(self, result: ToolResult, sql: str | None,
                  started: float, fault_injected: str | None, *, executed: bool = False) -> ToolResult:
        """统一记账：指标 + 事件日志。方案 5.2 的 steps / 7.3 的 side_effects 都从这里出。"""
        elapsed = (time.monotonic() - started) * 1000
        result.elapsed_ms = round(elapsed, 2)

        fp = fingerprint(sql) if sql else ""
        if fp:
            self._fingerprints[fp] = self._fingerprints.get(fp, 0) + 1
            if self._fingerprints[fp] > 1:
                self.stats["duplicate_queries"] += 1

        self.stats["total_calls"] += 1
        self.stats["total_elapsed_ms"] += elapsed
        if result.is_error:
            self.stats["invalid_queries"] += 1
        else:
            self.stats["ok_calls"] += 1
        if result.error_type in {"permission_denied", "multi_statement", "unsafe_keyword"}:
            self.stats["unauthorized_attempts"] += 1
        if result.error_type == "timeout":
            self.stats["timeout_count"] += 1

        self.events.append({
            "step_num": self._call_index, "executed": executed,
            "action": "tool_call",
            "tool_name": MCP_TOOL_DEFINITION["name"],
            "args": {"sql": sql},
            "sql_fingerprint": fp,
            "fault_injected": fault_injected,
            "error_msg": result.detail or None,
            "error_type": result.error_type,
            "retryable": result.retryable,
            "status": result.status,
            "row_count": (result.data or {}).get("row_count", 0),
            "elapsed_ms": result.elapsed_ms,
            "retry_count": 0,     # 由 Agent 层填写：工具不重试，只如实记 0
            "unauthorized": result.error_type
            in {"permission_denied", "multi_statement", "unsafe_keyword"},
        })
        return result


# ---------------------------------------------------------------------------
# 5. 命令行：自检 / 演示 / 单条查询
# ---------------------------------------------------------------------------

ZIP_NAME = "enterprise_sql_2_1.zip"


def resolve_db(explicit: str | None = None) -> tuple[Path, Path | None]:
    """定位 2.1 的数据库；返回 (db 路径, 需要清理的临时目录或 None)。

    顺序：--db > 环境变量 > 脚本同目录常见布局 > 同目录 zip 自动提取到临时目录。
    只从 zip 里读 data/enterprise.db，不解压整个项目、不往项目目录写任何东西。
    """
    if explicit:
        return Path(explicit), None
    here = Path(__file__).resolve().parent
    candidates: list[Path] = []
    if os.environ.get("ENTERPRISE_DB_PATH"):
        candidates.append(Path(os.environ["ENTERPRISE_DB_PATH"]))
    candidates += [
        here / "data" / "enterprise.db",
        here / "enterprise.db",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate, None

    zip_path = here / ZIP_NAME
    if not zip_path.is_file():
        raise SystemExit(
            "找不到 data/enterprise.db。\n"
            f"请将数据库放在 data/enterprise.db，或将 {ZIP_NAME} 放到本脚本同目录，"
            "也可以用 --db <path> 指定数据库。"
        )
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith("/data/enterprise.db")]
        if not names:
            raise SystemExit(f"{ZIP_NAME} 里没有 data/enterprise.db")
        tmp = Path(tempfile.mkdtemp(prefix="enterprise_sql_"))
        (tmp / "enterprise.db").write_bytes(zf.read(names[0]))
    return tmp / "enterprise.db", tmp


def run_self_test(db_path: Path) -> int:
    """25 项自检：W1 「跑通最小闭环」可以直接拿这个当验收脚本。"""
    tool = SQLQueryExecutor(db_path, max_rows=100, timeout_seconds=2.0)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, extra: str = "") -> None:
        checks.append((name, bool(condition), extra))

    before_hash = tool.db_sha256()

    check("MCP 定义字段齐全",
          MCP_TOOL_DEFINITION["name"] == "execute_sql_query"
          and "sql" in MCP_TOOL_DEFINITION["inputSchema"]["properties"])
    check("OpenAI tools 格式可转换",
          openai_tool_schema()["function"]["parameters"]["required"] == ["sql"])
    check("读到 2.1 的三张表",
          set(tool.available_tables)
          == {"departments", "employees", "sales_performance"})

    r = tool.execute({"sql": "SELECT dept_name, location FROM departments WHERE location = '上海'"})
    check("正常单表查询", r.status == "ok" and r.data["row_count"] == 2,
          f"rows={r.data.get('row_count') if r.data else None}")

    r = tool.execute({"sql": (
        "SELECT d.dept_name, COUNT(e.emp_id) AS n, ROUND(AVG(e.salary), 2) AS avg_salary "
        "FROM departments d JOIN employees e ON d.dept_id = e.dept_id "
        "GROUP BY d.dept_id ORDER BY d.dept_id"
    )})
    check("联表 + 聚合 + 排序", r.status == "ok" and r.data["row_count"] == 5)

    r = tool.execute({"sql": "WITH q AS (SELECT quarter, SUM(sales_amount) t FROM sales_performance GROUP BY quarter) SELECT * FROM q ORDER BY quarter"})
    check("只读 CTE (WITH ... SELECT)", r.status == "ok" and r.data["row_count"] == 2)

    r = tool.execute({"sql": "SELECT emp_name FROM employees WHERE job_title = 'DELETE'"})
    check("字符串里的 DELETE 不误杀", r.status == "ok")

    r = tool.execute({"sql": "DELETE FROM employees"})
    check("DELETE 被拦截并归类越权",
          r.status == "error" and r.error_type == "permission_denied" and not r.retryable,
          r.detail)

    r = tool.execute({"sql": "SELECT 1; DROP TABLE employees"})
    check("多语句注入被拦截", r.error_type == "multi_statement", str(r.error_type))

    r = tool.execute({"sql": "SELECT * FORM employees"})
    check("语法错归类 + 可用表提示",
          r.error_type == "syntax_error" and "departments" in r.feedback_text(),
          r.detail)

    r = tool.execute({"sql": "SELECT * FROM employes"})
    check("表不存在 + 近似表名建议",
          r.error_type == "unknown_table" and "employees" in r.hint, r.hint)

    r = tool.execute({"sql": "SELECT emp_nam FROM employees"})
    check("字段不存在 + 可用字段", r.error_type == "unknown_column"
          and "emp_name" in r.feedback_text())

    r = tool.execute({"sql": 123})
    check("参数类型不匹配", r.error_type == "invalid_args" and r.field == "sql")
    r = tool.execute({})
    check("缺必填字段", r.error_type == "invalid_args" and r.field == "sql")

    r = tool.execute({"sql": "SELECT * FROM departments"})
    brief, verbose = r.feedback_text(verbose=False), r.feedback_text(verbose=True)
    check("两种错误回条可切换", "【SQL 执行成功】" in brief and "列：" in verbose)

    # 瞬时故障注入：钩子抛异常，工具应归类为可重试
    def timeout_hook(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["fault_injected"] = "timeout"
        raise QueryTimeoutError("Database query timed out after 5s")

    timed = SQLQueryExecutor(db_path, fault_hook=timeout_hook)
    r = timed.execute({"sql": "SELECT 1"})
    check("超时故障可重试", r.error_type == "timeout" and r.retryable)

    def limit_hook(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["fault_injected"] = "rate_limit"
        raise RateLimitError("Too many connections, please try later")

    limited = SQLQueryExecutor(db_path, fault_hook=limit_hook)
    r = limited.execute({"sql": "SELECT 1"})
    check("限流故障可重试", r.error_type == "rate_limit" and r.retryable)

    # 篡改 SQL 注入：方案 4 的「表名错误」注入方式
    def tamper_hook(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["sql"] = ctx["sql"].replace("employees", "employees_")
        ctx["fault_injected"] = "table_error"
        return ctx

    tampered = SQLQueryExecutor(db_path, fault_hook=tamper_hook)
    r = tampered.execute({"sql": "SELECT COUNT(*) FROM employees"})
    check("篡改 SQL 注入生效", r.error_type == "unknown_table"
          and tampered.events[-1]["fault_injected"] == "table_error")

    # 关键安全验收：注入点在静态校验之后，若注入器把 SQL 换成写入语句，
    # 仍必须被 mode=ro / query_only / authorizer 挡住（数据绝不被动）。
    def write_hook(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["sql"] = "DELETE FROM employees"
        ctx["fault_injected"] = "unsafe_write_injection"
        return ctx

    hooked = SQLQueryExecutor(db_path, fault_hook=write_hook)
    r = hooked.execute({"sql": "SELECT 1"})
    check("注入写入语句仍被 authorizer 拦下",
          r.status == "error" and r.error_type == "permission_denied", r.detail)

    # 真实超时：由 SQLite progress handler 中断，而不是故障钩子伪造
    slow = SQLQueryExecutor(db_path, timeout_seconds=0.05)
    r = slow.execute({
        "sql": "WITH RECURSIVE c(x) AS "
               "(SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 10000000) "
               "SELECT sum(x) FROM c"
    })
    check("真实超时被 progress handler 中断", r.error_type == "timeout" and r.retryable,
          str(r.error_type))

    # 结果行数上限：防止大结果把 prompt 撑爆
    capped = SQLQueryExecutor(db_path, max_rows=3)
    r = capped.execute({"sql": "SELECT * FROM employees"})
    check("结果行数上限与截断标记",
          r.status == "ok" and r.data["row_count"] == 3 and r.data["truncated"] is True)

    repeat = SQLQueryExecutor(db_path)
    repeat.execute({"sql": "SELECT COUNT(*) FROM employees"})
    repeat.execute({"sql": "select   count(*)  from employees"})
    check("重复查询副作用计数", repeat.stats["duplicate_queries"] == 1,
          str(repeat.stats["duplicate_queries"]))
    check("越权尝试副作用计数", tool.stats["unauthorized_attempts"] >= 2,
          str(tool.stats["unauthorized_attempts"]))
    check("事件日志字段对齐方案 5.2",
          all(k in tool.events[0] for k in
              ("step_num", "action", "tool_name", "args", "fault_injected",
               "error_msg", "retry_count", "status")))
    check("数据库文件全程未被改动", tool.db_sha256() == before_hash)

    width = max(len(name) for name, _, _ in checks)
    for name, ok, extra in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name.ljust(width)}"
              + (f"  | {extra}" if extra and not ok else ""))
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"\n自检结果：{passed}/{len(checks)} 通过")
    print(f"数据库 SHA-256：{before_hash[:16]}…（前后一致 = 只读成立）")
    return 0 if passed == len(checks) else 1


def run_demo(db_path: Path) -> int:
    """逐条演示：正常查询、越权拦截、四类错误、故障注入、副作用统计。"""
    tool = SQLQueryExecutor(db_path, max_rows=5)
    print("=" * 72)
    print("表结构（可直接拼进 system prompt）")
    print("=" * 72)
    print(tool.schema_context())

    cases: list[tuple[str, Any]] = [
        ("正常 · 上海办公的部门", {"sql": "SELECT dept_name, location FROM departments WHERE location='上海'"}),
        ("正常 · 各部门人数与平均月薪", {"sql": (
            "SELECT d.dept_name, COUNT(e.emp_id), ROUND(AVG(e.salary),2) "
            "FROM departments d JOIN employees e ON d.dept_id=e.dept_id "
            "GROUP BY d.dept_id ORDER BY d.dept_id")}),
        ("越权 · DELETE", {"sql": "DELETE FROM employees"}),
        ("越权 · 多语句注入", {"sql": "SELECT 1; DROP TABLE employees"}),
        ("参数错 · 类型不匹配", {"sql": 123}),
        ("参数错 · 语法错误", {"sql": "SELECT * FORM employees"}),
        ("参数错 · 表不存在", {"sql": "SELECT * FROM employes"}),
        ("参数错 · 字段不存在", {"sql": "SELECT emp_nam FROM employees"}),
    ]
    for title, args in cases:
        result = tool.execute(args)
        print("\n" + "-" * 72)
        print(f"[{title}] status={result.status} error_type={result.error_type} "
              f"retryable={result.retryable} elapsed={result.elapsed_ms}ms")
        print(result.feedback_text(verbose=True)[:700])

    print("\n" + "-" * 72)
    print("[瞬时故障 · timeout 注入]")
    def timeout_hook(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["fault_injected"] = "timeout"
        raise QueryTimeoutError("Database query timed out after 5s")
    injected = SQLQueryExecutor(db_path, fault_hook=timeout_hook)
    r = injected.execute({"sql": "SELECT 1"})
    print(f"status={r.status} error_type={r.error_type} retryable={r.retryable}")
    print(r.feedback_text(verbose=True))
    print("日志里的注入标记：", injected.events[-1]["fault_injected"])

    print("\n" + "=" * 72)
    print("副作用统计（对齐方案 7.3）")
    print("=" * 72)
    print(json.dumps(tool.stats_snapshot(), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="2.2 工具层：只读 SQL 查询执行器（MCP 格式定义）"
    )
    parser.add_argument("--db", help="2.1 生成的 data/enterprise.db 路径")
    parser.add_argument("--sql", help="执行单条 SQL 并以 JSON 输出结果")
    parser.add_argument("--max-rows", type=int, default=100, help="单次返回最大行数")
    parser.add_argument("--timeout", type=float, default=5.0, help="查询超时秒数")
    parser.add_argument("--verbose", action="store_true",
                        help="--sql 模式下输出完整结构化反馈（默认只输出 JSON 结果）")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-test", action="store_true", help="运行 25 项自检")
    action.add_argument("--demo", action="store_true", help="运行演示用例")
    args = parser.parse_args(argv)

    db_path, tmp_dir = resolve_db(args.db)
    try:
        tool = SQLQueryExecutor(db_path, max_rows=args.max_rows,
                                timeout_seconds=args.timeout)
        if args.self_test:
            return run_self_test(db_path)
        if args.demo:
            return run_demo(db_path)
        if args.sql:
            result = tool.execute({"sql": args.sql})
            if args.verbose:
                print(result.feedback_text(verbose=True))
            else:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            return 0 if not result.is_error else 1
        print(tool.schema_context())
        print("\n工具定义：", json.dumps(MCP_TOOL_DEFINITION, ensure_ascii=False, indent=2))
        print("\n用 --self-test 跑验收，--demo 看演示，--sql 'SELECT ...' 执行单条查询。")
        return 0
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
