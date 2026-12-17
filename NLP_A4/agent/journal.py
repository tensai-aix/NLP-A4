"""为问答和评测提供同一个 JSONL 日志写入入口。"""

import json
from pathlib import Path
from typing import Iterable


DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "runs" / "eval.jsonl"
TIME_FIELDS = ("started_at", "finished_at", "elapsed_ms")


def _select(record: dict, fields: Iterable[str]) -> dict:
    """只保留已有的指定字段，兼容缺少新字段的旧日志。"""
    return {key: record[key] for key in fields if key in record}


def compact_record(record: dict) -> dict:
    """保留问答结果和恢复所需信息，删去重复的响应和查询反馈。"""
    if record.get("schema_version") == 5:
        return record

    entry = {"schema_version": 5, **_select(record, (
        "run_id", "trial_id", "repeat", "mode", "question_id", "question", "strategy", "model_snapshot",
        "evaluation_config", "schedule_index", "semantic", "effects", *TIME_FIELDS,
    ))}
    entry["source"] = record.get("source") or ("evaluation" if "grade" in record else "qa")
    if "finished_at" not in entry and "timestamp" in record:
        # 早期记录只有写日志的时间，不能把它当作精确的问答结束时间。
        entry["timestamp"] = record["timestamp"]
    entry["result"] = _select(record.get("result", {}), ("status", "answer", "model_turns", "tool_attempts"))

    snapshot = record.get("faults") or {}
    recovery = record.get("recovery") or {}
    kind = snapshot.get("kind") or record.get("fault")
    if kind:
        entry["fault"] = {"kind": kind}
        if kind != "clean":
            fault = entry["fault"]
            fault.update(_select(snapshot, ("target_call", "trigger_count")))
            if snapshot.get("config"):
                fault["config"] = snapshot["config"]
            injected = snapshot.get("triggered", False)
            triggered = recovery.get("triggered", injected)
            fault["triggered"] = triggered
            if injected != triggered:
                fault["injected"] = injected
            fault.update(_select(recovery, ("tool_recovered", "evidence_recovered", "recovered", "expected_errors", "actual_errors", "type_mismatch", "sequence_complete")))

    steps = []
    for step in record.get("steps", []):
        item = _select(step, (
            "turn", "attempt", "source", "actual_args", "action", "error_type", "executed", "expected_error", "origin", "rows_match_expected", *TIME_FIELDS,
        ))
        if step.get("fault_kind"):
            item["fault_kind"] = step["fault_kind"]
        if "proposed_args" in step and step["proposed_args"] != step.get("actual_args"):
            item["proposed_args"] = step["proposed_args"]
        steps.append(item)
    entry["steps"] = steps

    model_times = [
        _select(step, ("turn", "error", *TIME_FIELDS)) for step in record.get("model_steps", [])
    ]
    model_times = [step for step in model_times if step]
    if model_times:
        entry["model_steps"] = model_times
    usage = _select(record.get("usage") or {}, (
        "prompt_tokens", "completion_tokens", "missing_usage_calls",
        "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "missing_cache_usage_calls",
    ))
    if usage:
        entry["usage"] = usage
    if "grade" in record:
        entry["grade"] = _select(record["grade"], ("status", "correct"))
        entry.update(_select(record, ("budget", "db_unchanged", "diagnostics", "paired_first_call")))
        side_effects = _select(record.get("stats") or {}, ("duplicate_queries", "unauthorized_attempts"))
        if side_effects:
            entry["stats"] = side_effects
    return entry


def append_records(path: Path, records: Iterable[dict]) -> None:
    """将精简记录追加到日志文件，每行写一个 JSON 对象。"""
    batch = "".join(json.dumps(compact_record(record), ensure_ascii=False) + "\n" for record in records)
    if batch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(batch)
