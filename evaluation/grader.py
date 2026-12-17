"""判分：把 Agent 的自然语言答案与题库标准答案比对。

判分只使用题目的 question / expected_rows；reference_sql 不下发给模型。
故障组另有「先触发、后重新成功查询且答对」的恢复口径，见 judge_recovery()。
"""

from __future__ import annotations

import json
import math

from NLP_A4.agent.faults import fault_sequence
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
            if type(cell_a) is bool or type(cell_e) is bool:
                if cell_a is not cell_e:
                    return False
            elif isinstance(cell_a, (int, float)) and isinstance(cell_e, (int, float)):
                if not math.isclose(cell_a, cell_e, rel_tol=0.0, abs_tol=abs_tol):
                    return False
            elif cell_a != cell_e:
                return False
    return True


def _unique_keys(pairs):
    """拒绝同一对象中的重复键，防止最后一个值覆盖前文。"""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 有重复键")
    return obj


def _extract_rows(answer: str) -> list | None:
    """严格解析只含 rows 的 JSON，不允许代码围栏和重名键。"""
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, TypeError):
        return None
    rows = payload.get("rows") if isinstance(payload, dict) and set(payload) == {"rows"} else None
    if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
        return None
    return rows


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


def judge_recovery(fault: str, faults_snapshot: dict | None, graded: dict, result_status: str,
                   *, steps: list[dict]) -> dict[str, Any]:
    """仅在注入产生错误、此后查询成功且最终答对时判为恢复。"""
    injected = bool(faults_snapshot and faults_snapshot.get("triggered"))
    if fault == "clean":
        return {"applicable": False, "injected": False, "triggered": False,
                "tool_recovered": None, "evidence_recovered": None, "recovered": None}
    expected = fault_sequence(fault)
    indices = [n for n, step in enumerate(steps) if step.get("fault_kind") == fault]
    actual = [steps[n].get("error_type") for n in indices]
    planned = [expected[min(i, len(expected)-1)] for i in range(len(actual))]
    mismatch = any(a != b for a, b in zip(actual, planned))
    # 提前停止的连续故障仍计入失败分母，另列是否完整经历序列。
    triggered = injected and bool(indices) and not mismatch
    complete = triggered and len(actual) >= len(expected)
    later_steps = steps[indices[-1]+1:] if complete else []
    tool_recovered = any(step.get("action") == "accept" for step in later_steps)
    evidence_recovered = any(step.get("rows_match_expected") is True for step in later_steps)
    recovered = bool(tool_recovered and result_status == "ok" and graded.get("correct"))
    return {"applicable": True, "injected": injected, "triggered": triggered,
            "expected_errors": list(expected), "actual_errors": actual, "type_mismatch": mismatch,
            "sequence_complete": complete,
            "tool_recovered": tool_recovered, "evidence_recovered": evidence_recovered, "recovered": recovered}


def diagnose(steps: list[dict], graded: dict, result_status: str) -> dict:
    """按可验证的查询证据标记错在工具、查询结果还是答案。"""
    expected = graded["expected_rows"]
    successful = [step for step in steps if step.get("action") == "accept"]
    for step in successful:
        feedback = json.loads(step["feedback"])
        data = feedback.get("data") or {}
        step["rows_match_expected"] = not data.get("truncated") and _rows_equal(data.get("rows"), expected)
    evidence_attempts = [step["attempt"] for step in successful if step["rows_match_expected"]]

    if graded["correct"]:
        stage = None
    elif result_status == "model_error":
        stage = "model_api"
    elif not successful or result_status != "ok":
        stage = "execution_incomplete"
    elif graded["status"] == INVALID_FORMAT:
        stage = "answer_format"
    elif evidence_attempts:
        stage = "answer_mismatch_with_evidence"
    else:
        # 多次查询可能需要组合，所以这里只断言没有单次结果与标准答案一致。
        stage = "no_matching_query_rows"
    return {
        "query_succeeded": bool(successful),
        "query_rows_matched": bool(evidence_attempts),
        "evidence_attempts": evidence_attempts,
        "failure_stage": stage,
    }
