"""判分：把 Agent 的自然语言答案与题库标准答案比对。

判分只使用题目的 question / expected_rows；reference_sql 不下发给模型。
故障组另有「先触发、后重新成功查询且答对」的恢复口径，见 judge_recovery()。
"""

from __future__ import annotations

import json
import math
from typing import Any

# 答案格式后缀：与主循环 live 测试一致，要求模型只输出 JSON。
ANSWER_FORMAT_SUFFIX = (
    '\n请先查询数据库，最终只输出 JSON 对象 {"rows": [[...]]}。'
    "每个子数组代表一行，列按问题指定的顺序，数字用 JSON 数值，不要添加 Markdown。"
)

# 判分状态
CORRECT = "correct"
WRONG_ANSWER = "wrong_answer"
INVALID_FORMAT = "invalid_format"
NOT_OK = "not_ok"


def _rows_equal(actual: Any, expected: Any, abs_tol: float = 1e-6) -> bool:
    """逐行逐列比对；数值用容差比较，避免 1969000.0 与 1969000 误判。"""
    if not isinstance(actual, list) or not isinstance(expected, list):
        return False
    if len(actual) != len(expected):
        return False
    for row_a, row_e in zip(actual, expected):
        if not isinstance(row_a, list) or not isinstance(row_e, list):
            return False
        if len(row_a) != len(row_e):
            return False
        for cell_a, cell_e in zip(row_a, row_e):
            if isinstance(cell_a, (int, float)) and isinstance(cell_e, (int, float)):
                if not math.isclose(cell_a, cell_e, rel_tol=0.0, abs_tol=abs_tol):
                    return False
            elif cell_a != cell_e:
                return False
    return True


def _extract_rows(answer: str) -> list | None:
    """从答案文本中解析 rows。容忍外层 ```json 代码块。"""
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or "rows" not in payload:
        return None
    return payload["rows"]


def grade(status: str, answer: str | None, expected_rows: list) -> dict[str, Any]:
    """返回一条判分记录：status(判分)、correct(bool)、expected/actual、detail。"""
    if status != "ok":
        return {
            "status": NOT_OK,
            "correct": False,
            "expected_rows": expected_rows,
            "actual_rows": None,
            "detail": f"agent 未成功结束（status={status}）",
        }
    rows = _extract_rows(answer)
    if rows is None:
        return {
            "status": INVALID_FORMAT,
            "correct": False,
            "expected_rows": expected_rows,
            "actual_rows": None,
            "detail": "答案不是合法 JSON 对象或缺少 rows 字段",
        }
    correct = _rows_equal(rows, expected_rows)
    return {
        "status": CORRECT if correct else WRONG_ANSWER,
        "correct": correct,
        "expected_rows": expected_rows,
        "actual_rows": rows,
        "detail": "" if correct else "rows 与标准答案不一致",
    }


def judge_recovery(fault: str, faults_snapshot: dict | None, graded: dict, result_status: str) -> dict[str, Any]:
    """判定是否发生恢复。

    - clean：无故障，恢复口径不适用。
    - 故障组：必须「实际触发故障 + agent 成功结束 + 答对」才算恢复。
      故障未触发的 trial 单独标记，不计入恢复率分母。
    """
    triggered = bool(faults_snapshot and faults_snapshot.get("triggered"))
    if fault == "clean":
        return {"applicable": False, "triggered": triggered, "recovered": None}
    recovered = bool(triggered and result_status == "ok" and graded.get("correct"))
    return {"applicable": True, "triggered": triggered, "recovered": recovered}
