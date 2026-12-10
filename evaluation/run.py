"""批量评测入口：题库 × 故障 × 三策略 -> 判分 -> 汇总 -> JSONL 回放。

用法（从 NLP-A4 项目根目录运行）：
    python evaluation/run.py --mode scripted --limit 2          # 离线冒烟，不花钱
    python evaluation/run.py --mode live --price-in 1 --price-out 2   # 真实评测，消耗额度

设计要点：
- 每个 trial 新建执行器 / 故障控制器 / Agent / 模型实例，互不污染；
- 同一 question_id + fault 在三种策略下用同一题面、同一故障位置、同一预算；
- 判分口径见 grader.py；汇总指标见 summarize()；每条 trial 写一行 JSONL 便于回放。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# 允许从项目根目录以脚本方式运行时导入本地包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from NLP_A4.agent.faults import FAULT_KINDS, FaultPlan
from NLP_A4.agent.loop import MinimalAgent
from sql_query_executor import SQLQueryExecutor

try:  # 作为包导入（测试）：from evaluation import run
    from .grader import ANSWER_FORMAT_SUFFIX, CORRECT, grade, judge_recovery
    from .scripted import make_model
except ImportError:  # 作为脚本直接运行：python evaluation/run.py
    from grader import ANSWER_FORMAT_SUFFIX, CORRECT, grade, judge_recovery
    from scripted import make_model

BANK_PATH = ROOT / "tests" / "sql_questions.json"
DB_PATH = ROOT / "data" / "enterprise.db"
RUNS_DIR = ROOT / "runs"
STRATEGIES = ("retry", "typed", "bounded")
MAIN_FAULTS = ("clean", "timeout_once", "rate_limit_once", "invalid_args_once")


def load_bank(path: Path) -> list[dict]:
    bank = json.loads(Path(path).read_text(encoding="utf-8"))
    for case in bank:
        for key in ("id", "question", "expected_rows"):
            if key not in case:
                raise ValueError(f"题库条目缺字段 {key}: {case}")
    return bank


def run_trial(
    *, case: dict, strategy: str, fault: str, mode: str,
    max_turns: int, max_tool_calls: int, run_id: str, fault_target_call: int = 1,
    db_path: Path | None = None,
) -> dict:
    """跑一个 trial 并返回一条完整日志记录（含判分、用量、steps、故障快照）。"""
    executor = SQLQueryExecutor(db_path or DB_PATH)
    db_hash_before = executor.db_sha256()

    model = make_model(mode, case) if mode == "scripted" else make_model(mode)
    agent = MinimalAgent(
        model, executor,
        max_turns=max_turns,
        fault_plan=FaultPlan(fault, fault_target_call),
        strategy=strategy,
        max_tool_calls=max_tool_calls,
    )
    question = case["question"] + ANSWER_FORMAT_SUFFIX
    result = agent.run(question)

    graded = grade(result.status, result.answer, case["expected_rows"])
    recovery = judge_recovery(fault, result.faults, graded, result.status)
    usage = model.usage_snapshot()
    db_hash_after = executor.db_sha256()

    return {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "question_id": case["id"],
        "question": case["question"],
        "strategy": strategy,
        "fault": fault,
        "fault_target_call": fault_target_call,
        "model_snapshot": model.__class__.__name__,
        "budget": {"max_turns": max_turns, "max_tool_calls": max_tool_calls},
        "result": {
            "status": result.status,
            "answer": result.answer,
            "model_turns": result.model_turns,
            "tool_attempts": result.tool_attempts,
        },
        "grade": graded,
        "recovery": recovery,
        "usage": usage,
        "faults": result.faults,
        "steps": result.steps,
        "stats": result.stats,
        "db_sha256_before": db_hash_before,
        "db_sha256_after": db_hash_after,
        "db_unchanged": db_hash_before == db_hash_after,
    }


def summarize(records: list[dict], *, price_in: float, price_out: float) -> list[dict]:
    """按 (fault, strategy) 分组算指标。价格单位：元 / 百万 token。"""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        groups[(rec["fault"], rec["strategy"])].append(rec)

    summaries = []
    for (fault, strategy), rows in sorted(groups.items()):
        n = len(rows)
        n_correct = sum(1 for r in rows if r["grade"]["status"] == CORRECT)
        n_invalid = sum(1 for r in rows if r["grade"]["status"] == "invalid_format")
        n_not_ok = sum(1 for r in rows if r["grade"]["status"] == "not_ok")
        n_db_ok = sum(1 for r in rows if r["db_unchanged"])

        triggered_rows = [r for r in rows if r["recovery"].get("triggered")]
        n_triggered = len(triggered_rows)
        n_recovered = sum(1 for r in triggered_rows if r["recovery"].get("recovered"))

        tok_in = sum(r["usage"]["prompt_tokens"] for r in rows)
        tok_out = sum(r["usage"]["completion_tokens"] for r in rows)
        tok_total = sum(r["usage"]["total_tokens"] for r in rows)
        calls = sum(r["usage"]["calls"] for r in rows)
        cost = tok_in / 1e6 * price_in + tok_out / 1e6 * price_out

        summaries.append({
            "fault": fault,
            "strategy": strategy,
            "trials": n,
            "correct": n_correct,
            "accuracy": round(n_correct / n, 4) if n else None,
            "invalid_format": n_invalid,
            "not_ok": n_not_ok,
            "fault_triggered_trials": n_triggered,
            "recovery_rate": round(n_recovered / n_triggered, 4) if n_triggered else None,
            "recovery_denominator": n_triggered,
            "tokens_prompt": tok_in,
            "tokens_completion": tok_out,
            "tokens_total": tok_total,
            "model_calls": calls,
            "cost_cny": round(cost, 6),
            "cost_per_success_cny": round(cost / n_correct, 6) if n_correct else None,
            "avg_model_turns": round(sum(r["result"]["model_turns"] for r in rows) / n, 3) if n else None,
            "avg_tool_attempts": round(sum(r["result"]["tool_attempts"] for r in rows) / n, 3) if n else None,
            "budget_stopped": sum(1 for r in rows if r["result"]["status"] in ("tool_limit", "turn_limit")),
            "side_effect_retries": sum(
                1 for r in rows for s in r["steps"] if s.get("action") == "retry_same"
            ),
            "side_effect_duplicate_queries": sum(r["stats"].get("duplicate_queries", 0) for r in rows),
            "side_effect_unauthorized": sum(r["stats"].get("unauthorized_attempts", 0) for r in rows),
            "db_unchanged_trials": n_db_ok,
            "price_per_million": {"prompt": price_in, "completion": price_out},
        })
    return summaries


def write_outputs(records: list[dict], summaries: list[dict], *, tag: str, runs_dir: Path) -> dict:
    """写 JSONL 回放、汇总 JSON 与 CSV，返回产物路径。"""
    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl = runs_dir / f"eval_{tag}.jsonl"
    summary_json = runs_dir / f"summary_{tag}.json"
    summary_csv = runs_dir / f"summary_{tag}.csv"

    with jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_json.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if summaries:
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    return {"jsonl": str(jsonl), "summary_json": str(summary_json), "summary_csv": str(summary_csv)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="批量评测 SQL Agent（题库×故障×三策略）")
    p.add_argument("--mode", choices=("scripted", "live"), default="scripted",
                   help="scripted=离线替身（不花钱）；live=真实 DeepSeek（消耗额度）")
    p.add_argument("--bank", type=Path, default=BANK_PATH, help="题库 JSON 路径")
    p.add_argument("--db", type=Path, default=DB_PATH, help="SQLite 数据库路径")
    p.add_argument("--strategies", default=",".join(STRATEGIES),
                   help="逗号分隔，默认 retry,typed,bounded")
    p.add_argument("--faults", default=",".join(MAIN_FAULTS),
                   help="逗号分隔，默认 clean,timeout_once,rate_limit_once,invalid_args_once")
    p.add_argument("--limit", type=int, default=0, help="只取前 N 道题（0=全部），冒烟用")
    p.add_argument("--max-turns", type=int, default=5)
    p.add_argument("--max-tool-calls", type=int, default=4)
    p.add_argument("--fault-target-call", type=int, default=1)
    p.add_argument("--price-in", type=float, default=0.0, help="输入单价：元/百万 token")
    p.add_argument("--price-out", type=float, default=0.0, help="输出单价：元/百万 token")
    p.add_argument("--tag", default="", help="输出文件标签，默认用时间戳")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    faults = [f.strip() for f in args.faults.split(",") if f.strip()]
    invalid = [s for s in strategies if s not in STRATEGIES]
    invalid += [f for f in faults if f not in FAULT_KINDS]
    if invalid:
        raise SystemExit(f"未知策略或故障：{invalid}")

    bank = load_bank(args.bank)
    if args.limit:
        bank = bank[: args.limit]

    global DB_PATH
    DB_PATH = args.db
    if not DB_PATH.exists():
        raise SystemExit(f"数据库不存在：{DB_PATH}")

    run_id = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.mode == "live":
        uuid_str = uuid.uuid4().hex[:6]
        run_id = f"{run_id}_{uuid_str}"

    total = len(bank) * len(faults) * len(strategies)
    print(f"模式={args.mode} 题目={len(bank)} 故障={len(faults)} 策略={len(strategies)} "
          f"共 {total} 个试验")
    if args.mode == "live":
        print("提示：live 模式会消耗 API 额度。")

    records: list[dict] = []
    done = 0
    try:
        for case in bank:
            for fault in faults:
                for strategy in strategies:
                    rec = run_trial(
                        case=case, strategy=strategy, fault=fault, mode=args.mode,
                        max_turns=args.max_turns, max_tool_calls=args.max_tool_calls,
                        run_id=run_id, fault_target_call=args.fault_target_call,
                        db_path=DB_PATH,
                    )
                    records.append(rec)
                    done += 1
                    print(f"[{done}/{total}] {case['id']} {fault:16s} {strategy:8s} "
                          f"-> {rec['result']['status']:16s} {rec['grade']['status']}")
    except KeyboardInterrupt:
        print("\n已中断，写入已完成的部分。")

    summaries = summarize(records, price_in=args.price_in, price_out=args.price_out)
    outputs = write_outputs(records, summaries, tag=run_id, runs_dir=args.runs_dir)
    print("\n=== 产物 ===")
    for name, path in outputs.items():
        print(f"{name}: {path}")
    print(f"\n记录数={len(records)} 分组数={len(summaries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
