"""离线比较同一条 SQL 在 A、B 两库的结果，细分执行副作用并生成归档。"""

import gzip
import json
import re
from hashlib import sha256
from pathlib import Path

from NLP_A4.agent.journal import compact_record
from sql_query_executor import SQLQueryExecutor, fingerprint
from evaluation.grader import _rows_equal


def compare_sql(steps, db, expected):
    """仅回放已在主库返回完整标准行的 SQL，要求同一条在第二库也通过。"""
    last_error = max((i for i, s in enumerate(steps) if s.get("fault_kind") and s.get("error_type")), default=-1)
    candidates = [s for s in steps[last_error+1:] if s.get("rows_match_expected")]
    if not candidates:
        return {"matched": False, "reason": "no_single_matching_query"}
    executor = SQLQueryExecutor(db)
    for step in candidates:
        result = executor.execute(step["actual_args"])
        if not result.is_error and not result.data["truncated"] and _rows_equal(result.data["rows"], expected):
            return {"matched": True, "reason": "both_databases", "attempt": step["attempt"]}
    return {"matched": False, "reason": "variant_mismatch"}


def effects(steps):
    """按实际到达执行器、进入 SQLite 和成功返回三个阶段分别计数。"""
    out = dict(attempts=len(steps), local_retries=0, resends=0, model_repeats=0,
               executions=0, repeat_executions=0, repeat_successes=0)
    executed, successful = set(), set()
    proposals = []
    for step in steps:
        source = step["source"]
        out["local_retries"] += source == "retry"
        out["resends"] += source == "resend"
        if source == "model" and "proposed_args" in step:
            out["model_repeats"] += step["proposed_args"] in proposals
            proposals.append(step["proposed_args"])
        if not step.get("executed"):
            continue
        key = fingerprint(step["actual_args"]["sql"])
        out["executions"] += 1
        out["repeat_executions"] += key in executed
        executed.add(key)
        if step["action"] == "accept":
            out["repeat_successes"] += key in successful
            successful.add(key)
    return out


def redact(value):
    """递归屏蔽敏感字段，包括不带常见前缀的凭据。"""
    if isinstance(value, dict):
        return {k: "[REDACTED]" if re.fullmatch(
            r"(?i)(?:authorization|(?:[\w-]+[_-])?api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)",
            str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def encode(value):
    """只保存必要数据，不留密钥、授权头和访问令牌。"""
    line = json.dumps(redact(value), ensure_ascii=False, separators=(",", ":"))
    line = re.sub(r"(?i)(?:sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9._-]+)", "[REDACTED]", line)
    return (line + "\n").encode("utf-8")


def archive(directory, records, summaries, experiment):
    """每批各存一份完整轨迹、精简日志、汇总和可验哈希清单。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    run_id = experiment["run_id"]
    hashes = {}
    for suffix, items in (("trace.jsonl.gz", records), ("jsonl.gz", map(compact_record, records))):
        target = directory / f"{run_id}.{suffix}"
        with target.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as out:
            for item in items:
                out.write(encode(item))
        hashes[target.name] = sha256(target.read_bytes()).hexdigest()
    manifest = {"experiment": experiment, "sha256": hashes, "trials": len(records),
                "groups": [{k: v for k, v in group.items() if k != "experiment"} for group in summaries]}
    (directory / f"{run_id}.summary.json").write_bytes(encode(manifest))
