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
import math
import re
import random
import subprocess
import platform
import sys
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep
from urllib.parse import urlsplit

# 允许从项目根目录以脚本方式运行时导入本地包。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.audit import archive, compare_sql, effects
from NLP_A4.agent.model import BillingUnavailable
from NLP_A4.agent.prompts import system_prompt
from NLP_A4.agent.faults import FAULT_KINDS, FaultPlan
from NLP_A4.agent.journal import DEFAULT_LOG_PATH, append_records
from NLP_A4.agent.loop import MinimalAgent
from NLP_A4.agent.recovery import RECOVERY_STRATEGIES
from sql_query_executor import SQLQueryExecutor, openai_tool_schema

try:  # 作为包导入（测试）：from evaluation import run
    from .checkpoint import Checkpoint, unpublished_records
    from .grader import ANSWER_FORMAT_SUFFIX, CORRECT, diagnose, grade, judge_recovery
    from .paired import PairedModel, capture_first_call
    from .scripted import make_model
except ImportError:  # 作为脚本直接运行：python evaluation/run.py
    from checkpoint import Checkpoint, unpublished_records
    from grader import ANSWER_FORMAT_SUFFIX, CORRECT, diagnose, grade, judge_recovery
    from paired import PairedModel, capture_first_call
    from scripted import make_model

BANK_PATH = ROOT / "tests" / "sql_questions.json"
DB_PATH = ROOT / "data" / "enterprise.db"
RUNS_DIR = DEFAULT_LOG_PATH.parent
STRATEGIES = RECOVERY_STRATEGIES
MAIN_FAULTS = ("clean", "timeout_once", "rate_limit_once", "invalid_args_once")


def load_bank(path: Path) -> list[dict]:
    """读取带题号、问题和标准结果的题库。"""
    bank = json.loads(Path(path).read_text(encoding="utf-8"))
    for case in bank:
        for key in ("id", "question", "expected_rows"):
            if key not in case:
                raise ValueError(f"题库条目缺字段 {key}: {case}")
    if len({case["id"] for case in bank}) != len(bank):
        raise ValueError("题库中的题号必须唯一。")
    return bank


def run_trial(
    *, case: dict, strategy: str, fault: str, mode: str,
    max_turns: int, max_tool_calls: int, run_id: str, fault_target_call: int = 1,
    db_path: Path | None = None, fault_plan: FaultPlan | None = None,
    max_retries: int = 1, max_repairs: int = 1, first_call: dict | None = None,
    variant_db=None, local_retry=True, feedback="structured", pacer=None,
) -> dict:
    """跑一个 trial 并返回一条完整日志记录（含判分、用量、steps、故障快照）。"""
    executor = SQLQueryExecutor(db_path or DB_PATH)
    db_hash_before = executor.db_sha256()

    model = make_model(mode, case) if mode == "scripted" else make_model(mode)
    if mode == "live" and pacer is not None:
        model.before_request = pacer
        model.batch_stop = getattr(pacer, "stop", None)
    if first_call is not None:
        model = PairedModel(model, first_call)
    plan = fault_plan if fault_plan is not None else FaultPlan(fault, fault_target_call)
    if plan.kind != fault:
        raise ValueError("试验故障与故障计划不一致。")
    agent = MinimalAgent(
        model, executor,
        max_turns=max_turns,
        fault_plan=plan,
        strategy=strategy,
        max_tool_calls=max_tool_calls,
        max_retries=max_retries,
        max_repairs=max_repairs, local_retry=local_retry, feedback=feedback,
    )
    question = case["question"] + ANSWER_FORMAT_SUFFIX
    result = agent.run(question)

    graded = grade(result.status, result.answer, case["expected_rows"])
    diagnostics = diagnose(result.steps, graded, result.status)
    recovery = judge_recovery(fault, result.faults, graded, result.status, steps=result.steps)
    db_hash_after = executor.db_sha256()
    record = agent.build_record(case["question"], result, mode=mode, source="evaluation", run_id=run_id)
    record["effects"] = effects(result.steps)
    if variant_db is not None:
        record["semantic"] = compare_sql(result.steps, variant_db, case["expected_variant_rows"])
    if first_call is not None:
        record["paired_first_call"] = {
            key: first_call[key] for key in ("initial_status", "response_sha256", "elapsed_ms") if key in first_call
        }
        record["provider_usage"] = model.continuation_usage()

    return {
        **record,
        "question_id": case["id"],
        "grade": graded,
        "recovery": recovery,
        "diagnostics": diagnostics,
        "db_sha256_before": db_hash_before,
        "db_sha256_after": db_hash_after,
        "db_unchanged": db_hash_before == db_hash_after,
    }


def collect_usage(snapshots) -> dict:
    """合计请求次数、token 及供应商用量字段缺失次数。"""
    totals = Counter({field: 0 for field in (
        "calls", "prompt_tokens", "completion_tokens", "total_tokens", "missing_usage_calls",
        "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "missing_cache_usage_calls",
    )})
    for snapshot in snapshots:
        totals.update(snapshot)
    return dict(totals)


def estimate_cost(usage: dict, *, live: bool, price_in, price_out, price_in_cache_hit) -> float | None:
    """按显式提供的单价估算，缺少计费用量时留空。"""
    if not live or usage["missing_usage_calls"] or price_in is None or price_out is None:
        return None
    if price_in_cache_hit is None:
        input_cost = usage["prompt_tokens"] * price_in
    else:
        if usage["missing_cache_usage_calls"]:
            return None
        input_cost = (usage["prompt_cache_hit_tokens"] * price_in_cache_hit
                      + usage["prompt_cache_miss_tokens"] * price_in)
    return (input_cost + usage["completion_tokens"] * price_out) / 1e6


def collect_effects(rows):
    """汇总一组试验的各类工具副作用。"""
    counts = Counter()
    for row in rows:
        counts.update(row.get("effects", {}))
    return dict(counts)


def summarize(records: list[dict], *, price_in: float | None, price_out: float | None,
              price_in_cache_hit: float | None = None) -> list[dict]:
    """按故障、策略和恢复上限分组，统计正确率、恢复、耗时与用量。"""
    groups = defaultdict(list)
    for rec in records:
        budget = rec.get("budget", {})
        groups[(rec["fault"], rec["strategy"], budget.get("max_retries", 1), budget.get("max_repairs", 1))].append(rec)

    summaries = []
    for (fault, strategy, max_retries, max_repairs), rows in sorted(groups.items()):
        n = len(rows)
        n_correct = sum(1 for r in rows if r["grade"]["status"] == CORRECT)
        n_invalid = sum(1 for r in rows if r["grade"]["status"] == "invalid_format")
        n_not_ok = sum(1 for r in rows if r["grade"]["status"] == "not_ok")
        n_db_ok = sum(1 for r in rows if r["db_unchanged"])

        triggered_rows = [r for r in rows if r["recovery"].get("triggered")]
        n_triggered = len(triggered_rows)
        n_recovered = sum(1 for r in triggered_rows if r["recovery"].get("recovered"))

        usage = collect_usage(r["usage"] for r in rows)
        recovery_usage = collect_usage(r["usage"] for r in triggered_rows)
        recovery_cost = estimate_cost(recovery_usage, live=all(r["mode"] == "live" for r in rows),
                                      price_in=price_in, price_out=price_out, price_in_cache_hit=price_in_cache_hit)
        durations = [r["elapsed_ms"] + r.get("paired_first_call", {}).get("elapsed_ms", 0)
                     for r in rows if r.get("elapsed_ms") is not None]
        cost = estimate_cost(usage, live=all(r["mode"] == "live" for r in rows),
                             price_in=price_in, price_out=price_out, price_in_cache_hit=price_in_cache_hit)
        pair_statuses = Counter(r["paired_first_call"]["initial_status"] for r in rows if "paired_first_call" in r)
        failure_stages = Counter(r["diagnostics"]["failure_stage"] for r in rows
                                 if r.get("diagnostics", {}).get("failure_stage"))
        repeat_sizes = Counter(r.get("repeat", 1) for r in rows)
        repeat_correct = Counter(r.get("repeat", 1) for r in rows if r["grade"]["correct"])

        summaries.append({
            "fault": fault,
            "strategy": strategy,
            "max_retries": max_retries if strategy.startswith("bounded") else None,
            "max_repairs": max_repairs if strategy.startswith("bounded") else None,
            "trials": n,
            "started_at": min((r["started_at"] for r in rows if r.get("started_at")), default=None),
            "finished_at": max((r["finished_at"] for r in rows if r.get("finished_at")), default=None),
            "avg_elapsed_ms": round(sum(durations) / len(durations), 2) if durations else None,
            "correct": n_correct,
            "accuracy": round(n_correct / n, 4) if n else None,
            "accuracy_by_repeat": {str(index): round(repeat_correct[index] / size, 4)
                                   for index, size in sorted(repeat_sizes.items())},
            "invalid_format": n_invalid,
            "not_ok": n_not_ok,
            "model_errors": sum(1 for r in rows if r["result"]["status"] == "model_error"),
            "type_mismatches": sum(bool(r["recovery"].get("type_mismatch")) for r in rows),
            "incomplete_sequences": sum(not r["recovery"].get("sequence_complete", True) for r in triggered_rows),
            "dual_db_correct": sum(r["semantic"]["matched"] and r["grade"]["correct"] for r in rows)
                               if "semantic" in rows[0] else None,
            "effects": collect_effects(rows),
            "fault_injected_trials": sum(1 for r in rows if r["recovery"].get("injected")),
            "fault_triggered_trials": n_triggered,
            "recovery_rate": round(n_recovered / n_triggered, 4) if n_triggered else None,
            "recovery_denominator": n_triggered,
            "recovered": n_recovered,
            "tokens_per_recovery": round(recovery_usage["total_tokens"] / n_recovered, 2)
                                   if n_recovered and not recovery_usage["missing_usage_calls"] else None,
            "cost_per_recovery_cny": round(recovery_cost / n_recovered, 6)
                                     if recovery_cost is not None and n_recovered else None,
            "tool_recovery_rate": round(sum(r["recovery"].get("tool_recovered", False) for r in triggered_rows)
                                        / n_triggered, 4) if n_triggered else None,
            "evidence_recovery_rate": round(sum(r["recovery"].get("evidence_recovered", False) for r in triggered_rows)
                                            / n_triggered, 4) if n_triggered else None,
            "query_succeeded_trials": sum(r.get("diagnostics", {}).get("query_succeeded", False) for r in rows),
            "query_rows_matched_trials": sum(r.get("diagnostics", {}).get("query_rows_matched", False) for r in rows),
            "failure_stages": dict(sorted(failure_stages.items())),
            "paired_initial_statuses": dict(sorted(pair_statuses.items())) if pair_statuses else None,
            "paired_valid_trials": pair_statuses["valid"] if pair_statuses else None,
            "tokens_prompt": usage["prompt_tokens"],
            "tokens_completion": usage["completion_tokens"],
            "tokens_total": usage["total_tokens"],
            "tokens_per_success": round(usage["total_tokens"] / n_correct, 2) if n_correct and not usage["missing_usage_calls"] else None,
            "tokens_prompt_cache_hit": usage["prompt_cache_hit_tokens"],
            "tokens_prompt_cache_miss": usage["prompt_cache_miss_tokens"],
            "model_calls": usage["calls"],
            "model_calls_without_usage": usage["missing_usage_calls"],
            "model_calls_without_cache_usage": usage["missing_cache_usage_calls"],
            "cost_cny": round(cost, 6) if cost is not None else None,
            "cost_per_success_cny": round(cost / n_correct, 6) if cost is not None and n_correct else None,
            "avg_model_turns": round(sum(r["result"]["model_turns"] for r in rows) / n, 3) if n else None,
            "avg_tool_attempts": round(sum(r["result"]["tool_attempts"] for r in rows) / n, 3) if n else None,
            "budget_stopped": sum(1 for r in rows if r["result"]["status"] in ("tool_limit", "turn_limit")),
            "side_effect_retries": sum(
                1 for r in rows for s in r["steps"] if s.get("source") == "retry"
            ),
            "side_effect_duplicate_queries": sum(r["stats"].get("duplicate_queries", 0) for r in rows),
            "side_effect_unauthorized": sum(r["stats"].get("unauthorized_attempts", 0) for r in rows),
            "db_unchanged_trials": n_db_ok,
            "price_per_million": {"prompt": price_in, "completion": price_out, "prompt_cache_hit": price_in_cache_hit},
        })
    return summaries


def write_outputs(records: list[dict], summaries: list[dict], *, runs_dir: Path) -> dict:
    """追加逐次日志，并更新本轮评测的固定汇总文件。"""
    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl = runs_dir / DEFAULT_LOG_PATH.name
    summary_json = runs_dir / "summary.json"
    summary_csv = runs_dir / "summary.csv"

    append_records(jsonl, records)
    if summaries:
        summary_json.write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    return {"jsonl": str(jsonl), "summary_json": str(summary_json), "summary_csv": str(summary_csv)}


def build_parser() -> argparse.ArgumentParser:
    """定义评测矩阵、故障配置、预算和输出参数。"""
    p = argparse.ArgumentParser(description="批量评测 SQL Agent（题库 × 故障 × 策略配置）")
    p.add_argument("--mode", choices=("scripted", "live"), default="scripted",
                   help="scripted=离线替身（不花钱）；live=真实 DeepSeek（消耗额度）")
    p.add_argument("--bank", type=Path, default=BANK_PATH, help="题库 JSON 路径")
    p.add_argument("--db", type=Path, default=DB_PATH, help="SQLite 数据库路径")
    p.add_argument("--strategies", default="retry,typed,bounded",
                   help="逗号分隔，默认 retry,typed,bounded，可加 resend")
    p.add_argument("--faults", default=",".join(MAIN_FAULTS),
                   help="逗号分隔，默认 clean,timeout_once,rate_limit_once,invalid_args_once")
    p.add_argument("--limit", type=int, default=0, help="只取前 N 道题（0=全部），冒烟用")
    p.add_argument("--question-ids", help="逗号分隔，指定题号，例如 Q01,Q56,Q92")
    p.add_argument("--difficulty", help="筛选题库中的难度标签")
    p.add_argument("--max-turns", type=int, default=5)
    p.add_argument("--max-tool-calls", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=1, help="bounded 的原样重试上限")
    p.add_argument("--max-repairs", type=int, default=1, help="bounded 的模型修正上限")
    p.add_argument("--repair-limits", help="对 bounded 扫描多个修正上限，例如 0,1,2")
    p.add_argument("--fault-target-call", type=int, default=1)
    p.add_argument("--fault-config", action="append", default=[], metavar="FAULT=PATH",
                   help="为指定故障读取 JSON 配置；可多次传入")
    p.add_argument("--paired-first-call", action="store_true", help="同题同轮重放首轮模型响应")
    p.add_argument("--repeat", type=int, default=1, help="所选题目重复运行次数")
    p.add_argument("--workers", type=int, default=1, help="并行运行的题目轮次数")
    p.add_argument("--retry-limits", help="分别扫描 bounded 重试上限，例如 0,1,2,3")
    p.add_argument("--paired-controls", action="store_true",
                   help="同一首轮追加 bounded_model、bounded_plain 两种单变量消融")
    p.add_argument("--transient-mode", choices=("local", "model"), default="local",
                   help="仅切换 bounded 对瞬时错误的动作，仍占用同样的重试额度")
    p.add_argument("--feedback", choices=("structured", "plain"), default="structured")
    p.add_argument("--variant-db", type=Path, help="在第二库离线校验同一条 SQL")
    p.add_argument("--schedule-seed", type=int, help="随机化题目与组内顺序，和模型采样无关")
    p.add_argument("--request-interval", type=float, default=0.0, help="同一进程中两次真实模型请求之间的最短秒数")
    p.add_argument("--archive-dir", type=Path, help="每批额外保存压缩轨迹、精简日志与汇总")
    p.add_argument("--price-in", type=float, help="输入单价，有缓存单价时表示未命中价格：元/百万 token")
    p.add_argument("--price-in-cache-hit", type=float, help="缓存命中输入单价：元/百万 token")
    p.add_argument("--price-out", type=float, help="输出单价：元/百万 token")
    p.add_argument("--tag", default="", help="写入 run_id 的批次标签，默认用时间戳")
    p.add_argument("--resume", metavar="RUN_ID", help="继续同配置的未完成批次")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return p


def describe_experiment(args, bank: list[dict], plans: dict, variants: list[tuple], prices: dict) -> dict:
    """用题库、数据库与执行代码的内容指纹固定本轮实验配置。"""
    source_files = sorted([*ROOT.glob("evaluation/*.py"), *ROOT.glob("NLP_A4/agent/*.py"),
                           ROOT / "sql_query_executor.py"])
    code = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in source_files}
    model = {"name": "ScriptedModel"}
    if args.mode == "live":
        client = make_model(args.mode)
        model = {"name": client.model, "temperature": client.temperature, "host": urlsplit(client.url).hostname,
                 "endpoint_sha256": sha256(client.url.encode()).hexdigest()}
    prompt = system_prompt(SQLQueryExecutor(args.db).schema_context())
    return {
        "prompt_sha256": sha256(prompt.encode()).hexdigest(), "tool_definition": openai_tool_schema(),
        "request_interval": args.request_interval, "schedule_seed": args.schedule_seed, "feedback": args.feedback, "transient_mode": args.transient_mode,
        "variant_sha256": SQLQueryExecutor(args.variant_db).db_sha256() if args.variant_db else None,
        "mode": args.mode, "model": model, "code_sha256": sha256(json.dumps(code).encode()).hexdigest(),
        "bank_sha256": sha256(args.bank.read_bytes()).hexdigest(),
        "db_sha256": SQLQueryExecutor(args.db).db_sha256(),
        "question_ids": [case["id"] for case in bank],
        "faults": [{"kind": plan.kind, "target_call": plan.target_call, "config": plan.config} for plan in plans.values()],
        "variants": [{"strategy": strategy, "max_repairs": limit, "max_retries": retries}
                     for strategy, limit, retries in variants],
        "max_turns": args.max_turns, "max_tool_calls": args.max_tool_calls,
        "max_retries": args.max_retries, "repeat": args.repeat, "paired_first_call": args.paired_first_call,
        "prices": prices,
    }


def run_unit(key: str, case: dict, repeat: int, *, args, plans: dict, variants: list[tuple],
             run_id: str, config_sha: str, stop: Event) -> dict | None:
    """用独立模型和执行器跑完一道题的一轮对照。"""
    if stop.is_set():
        return None
    first_call = None
    if args.paired_first_call:
        model = make_model(args.mode, case) if args.mode == "scripted" else make_model(args.mode)
        if args.mode == "live":
            model.before_request = args.pacer
            model.batch_stop = args.pacer.stop
        first_call = capture_first_call(model, SQLQueryExecutor(args.db), case["question"] + ANSWER_FORMAT_SUFFIX)
    records = []
    jobs = [(f, v) for f in plans for v in variants]
    if args.schedule_seed is not None:
        random.Random(f"{args.schedule_seed}:{key}").shuffle(jobs)
    for index, (fault, (strategy, repairs, retries)) in enumerate(jobs):
        plan = plans[fault]
        if stop.is_set():
            return None
        row = run_trial(
            case=case, strategy=strategy.split("_")[0], fault=fault, mode=args.mode,
            max_turns=args.max_turns, max_tool_calls=args.max_tool_calls,
            run_id=run_id, db_path=args.db, fault_plan=plan,
            max_retries=retries, max_repairs=repairs, first_call=first_call,
            variant_db=args.variant_db, pacer=args.pacer, local_retry=args.transient_mode == "local" and strategy != "bounded_model",
            feedback="plain" if strategy == "bounded_plain" else args.feedback,
        )
        row.update(strategy=strategy, trial_id=f"{key}:{fault}:{strategy}:{repairs}:{retries}", repeat=repeat, schedule_index=index, evaluation_config=config_sha)
        records.append(row)
    return {"key": key, "records": records, "shared_usage": first_call["usage"] if first_call else {}}


def run_pending(checkpoint: Checkpoint, tasks: list, evaluate, workers: int, stop: Event) -> None:
    """并行或串行运行未完成的题目轮次，由主线程保存断点。"""
    pending = [task for task in tasks if task[0] not in checkpoint.units]

    def save_completed(unit):
        """保存一次完成的对照，并更新可见进度。"""
        if unit is None:
            return
        checkpoint.save(unit)
        print(f"[{len(checkpoint.units)}/{len(tasks)}] {unit['key']} 完成 {len(unit['records'])} 个试验", flush=True)

    if workers == 1:
        for task in pending:
            save_completed(evaluate(*task))
        return
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = []
    try:
        for task in pending:
            futures.append(pool.submit(evaluate, *task))
        for future in as_completed(futures):
            save_completed(future.result())
    except (KeyboardInterrupt, BillingUnavailable):
        stop.set()
        pool.shutdown(cancel_futures=True)
        for future in futures:
            if not future.cancelled() and future.exception() is None:
                unit = future.result()
                if unit is not None and unit["key"] not in checkpoint.units:
                    save_completed(unit)
        raise
    finally:
        stop.set()
        pool.shutdown(cancel_futures=True)


def compare_pairs(summaries: list[dict], records: list[dict], baseline: tuple) -> None:
    """用同故障、同题和同轮次的有效首轮计算胜、负、平。"""
    matched = defaultdict(dict)
    for signal in records:
        if signal["paired_first_call"]["initial_status"] == "valid":
            strategy = signal["strategy"]
            variant = (strategy, signal["budget"]["max_repairs"], signal["budget"]["max_retries"]) if strategy.startswith("bounded") else (strategy, None, None)
            if signal["fault"] != "clean" and not signal["recovery"]["triggered"]:
                continue
            key = signal["question_id"], signal["repeat"], signal["paired_first_call"]["response_sha256"]
            success = signal["grade"]["correct"] if signal["fault"] == "clean" else signal["recovery"]["recovered"]
            matched[(signal["fault"], *variant)][key] = success
    if baseline[0] != "bounded":
        baseline = (baseline[0], None, None)
    for row in summaries:
        variant = row["strategy"], row["max_repairs"], row["max_retries"]
        reference = matched[(row["fault"], *baseline)]
        candidate = matched[(row["fault"], *variant)]
        delta = Counter(candidate[key] - reference[key] for key in candidate.keys() & reference.keys())
        row["paired_vs_baseline"] = {
            "strategy": baseline[0], "max_repairs": baseline[1], "max_retries": baseline[2],
            "wins": delta[1], "losses": delta[-1], "ties": delta[0], "pairs": sum(delta.values()),
        }


def publish_batch(checkpoint: Checkpoint, tasks: list, *, settings: dict, run_id: str, config_sha: str,
                  workers: int, runs_dir: Path, resume: bool, archive_dir=None) -> tuple[dict, int, int]:
    """汇总已完成的矩阵，写完正式产物后才删除断点。"""
    units = [checkpoint.units[key] for key, _, _ in tasks]
    records = [row for unit in units for row in unit["records"]]
    prices = settings["prices"]
    summaries = summarize(records, **prices)
    if settings["paired_first_call"]:
        variants = settings["variants"]
        baseline = next((variant for variant in variants if variant["strategy"] == "retry"), variants[0])
        compare_pairs(summaries, records, (baseline["strategy"], baseline["max_repairs"], baseline["max_retries"]))
    shared_usage = collect_usage(unit["shared_usage"] for unit in units)
    continuation_usage = collect_usage(row.get("provider_usage", row["usage"]) for row in records)
    provider_usage = collect_usage((shared_usage, continuation_usage))
    cost = estimate_cost(provider_usage, live=settings["mode"] == "live", **prices)
    experiment = {"run_id": run_id, "config_sha256": config_sha, "settings": settings, "workers_at_finish": workers,
                  "shared_usage": shared_usage, "provider_usage": provider_usage,
                  "provider_cost_cny": round(cost, 6) if cost is not None else None}
    experiment["api_error_units"] = [
        unit["key"] for unit in units if any(r["result"]["status"] == "model_error" for r in unit["records"])
    ]
    experiment["python"] = platform.python_version()
    try:
        experiment["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                          stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        experiment["git_head"] = None
    experiment["scheduled_units"] = [unit["key"] for unit in units]
    experiment["completed_units"] = list(checkpoint.units)
    if archive_dir:
        archive(archive_dir, records, summaries, experiment)
    for row in summaries:
        row["experiment"] = experiment
    unpublished = unpublished_records(runs_dir / DEFAULT_LOG_PATH.name, records) if resume else records
    outputs = write_outputs(unpublished, summaries, runs_dir=runs_dir)
    checkpoint.path.unlink()
    return outputs, len(records), len(summaries)


class RequestPacer:
    """限制进程内请求启动频率；不自动重发失败请求。"""

    def __init__(self, interval):
        """设定最小间隔，首个请求立即执行。"""
        self.stop = Event()
        self.interval = interval
        self.lock = Lock()
        self.next_time = 0.0

    def __call__(self):
        """共享时钟限制突发流量，包括首轮和后续模型请求。"""
        with self.lock:
            delay = self.next_time - monotonic()
            if delay > 0:
                sleep(delay)
            if self.stop.is_set():
                raise BillingUnavailable("模型接口返回 HTTP 402")
            self.next_time = monotonic() + self.interval


def main(argv=None) -> int:
    """批量运行试验，并写出逐条轨迹和分组指标。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.request_interval) or args.request_interval < 0:
        parser.error("请求间隔须为非负有限数")
    args.pacer = RequestPacer(args.request_interval)

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    faults = [f.strip() for f in args.faults.split(",") if f.strip()]
    invalid = [s for s in strategies if s not in STRATEGIES]
    invalid += [f for f in faults if f not in FAULT_KINDS]
    if invalid:
        parser.error(f"未知策略或故障：{invalid}")
    if not strategies or not faults or len(set(strategies)) != len(strategies) or len(set(faults)) != len(faults):
        parser.error("策略和故障列表不能为空或包含重复项。")
    if min(args.limit, args.max_retries, args.max_repairs) < 0 or min(
        args.max_turns, args.max_tool_calls, args.fault_target_call, args.repeat, args.workers
    ) < 1:
        parser.error("调用预算、故障位置、重复轮数和并行数须为正整数，题数和恢复上限不能为负。")
    if (args.tag and args.resume) or any(value and not re.fullmatch(r"[\w.-]+", value)
                                        for value in (args.tag, args.resume)):
        parser.error("--tag 与 --resume 不能同时使用，只接受字母、数字、下划线、连字符和点。")

    repair_limits = [args.max_repairs]
    if args.repair_limits is not None:
        try:
            repair_limits = [int(value) for value in args.repair_limits.split(",")]
        except ValueError:
            parser.error("--repair-limits 接受逗号分隔的非负整数。")
        if "bounded" not in strategies or min(repair_limits) < 0 or len(set(repair_limits)) != len(repair_limits):
            parser.error("--repair-limits 需要选择 bounded，且上限非负、无重复。")
    retry_limits = [args.max_retries]
    if args.retry_limits is not None:
        try:
            retry_limits = [int(v) for v in args.retry_limits.split(",")]
        except ValueError:
            parser.error("--retry-limits 接受逗号分隔的非负整数")
        if "bounded" not in strategies or min(retry_limits) < 0 or len(set(retry_limits)) != len(retry_limits):
            parser.error("--retry-limits 需要 bounded 及不重复的非负上限")
    variants = [(s, cap, retries) for s in strategies
                for cap in (repair_limits if s == "bounded" else [args.max_repairs])
                for retries in (retry_limits if s == "bounded" else [args.max_retries])]

    if args.paired_controls:
        if ("bounded" not in strategies or not args.paired_first_call or args.transient_mode != "local"
                or args.feedback != "structured" or args.retry_limits or args.repair_limits):
            parser.error("配对消融需要默认反馈、本地重试、首轮配对、bounded 和固定上限")
        variants.extend((label, args.max_repairs, args.max_retries) for label in ("bounded_model", "bounded_plain"))
    prices = dict(price_in=args.price_in, price_out=args.price_out, price_in_cache_hit=args.price_in_cache_hit)
    if (any(value is not None and (not math.isfinite(value) or value < 0) for value in prices.values())
        or (any(value is not None for value in prices.values()) and (args.price_in is None or args.price_out is None))):
        parser.error("价格须为有限非负数，且提供价格时至少同时设置 --price-in 和 --price-out。")

    plans = {fault: FaultPlan(fault, args.fault_target_call) for fault in faults}
    configured = set()
    for item in args.fault_config:
        kind, separator, path = item.partition("=")
        if not separator or not path or kind not in plans or kind in configured:
            parser.error("--fault-config 需要为每个已选故障提供一个 FAULT=PATH。")
        try:
            plans[kind] = FaultPlan.from_file(kind, args.fault_target_call, Path(path))
        except (OSError, ValueError) as exc:
            parser.error(f"故障配置无效：{exc}")
        configured.add(kind)

    try:
        bank = load_bank(args.bank)
    except (OSError, ValueError) as exc:
        parser.error(f"题库无效：{exc}")
    if args.question_ids is not None:
        requested = {value.strip() for value in args.question_ids.split(",")}
        unknown = requested - {case["id"] for case in bank}
        if unknown:
            parser.error(f"未知题号：{', '.join(sorted(unknown))}")
        bank = [case for case in bank if case["id"] in requested]
    if args.difficulty is not None:
        bank = [case for case in bank if case.get("difficulty") == args.difficulty]
    if args.limit:
        bank = bank[: args.limit]
    if not bank:
        parser.error("没有符合筛选条件的题目。")

    if args.variant_db:
        if not args.variant_db.is_file() or args.variant_db.resolve() == args.db.resolve():
            parser.error("请指定独立的第二测试库")
        if any("expected_variant_rows" not in case for case in bank):
            parser.error("双库校验需要每题的 expected_variant_rows")
    if not args.db.is_file():
        parser.error(f"数据库不存在：{args.db}")

    # 在发起付费请求前核对题库与实际使用的每份数据库。
    for path, field in ((args.db, "expected_rows"), (args.variant_db, "expected_variant_rows")):
        if path is None:
            continue
        validator = SQLQueryExecutor(path)
        for case in bank:
            if "reference_sql" not in case:
                if args.mode == "scripted":
                    parser.error(f"{case['id']} 缺少离线参考查询")
                continue
            check = validator.execute({"sql": case["reference_sql"]})
            if check.is_error or check.data["truncated"] or check.data["rows"] != case[field]:
                parser.error(f"{case['id']} 与数据库 {path.name} 的 {field} 不匹配")
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.resume or f"{tag}_{uuid.uuid4().hex[:8]}"
    checkpoint_path = args.runs_dir / f".checkpoint_{run_id}.jsonl"
    try:
        settings = describe_experiment(args, bank, plans, variants, prices)
        checkpoint = Checkpoint(checkpoint_path, settings, resume=bool(args.resume))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"无法初始化评测：{exc}")
    config_sha = sha256(json.dumps(settings, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    tasks = [(f"{repeat}:{case['id']}", case, repeat) for repeat in range(1, args.repeat + 1) for case in bank]
    if args.schedule_seed is not None:
        random.Random(args.schedule_seed).shuffle(tasks)
    total = len(tasks) * len(faults) * len(variants)
    print(f"run_id={run_id} 模式={args.mode} 题目={len(bank)} 重复={args.repeat} 并行={args.workers} "
          f"故障={len(faults)} 策略配置={len(variants)} 共 {total} 个试验", flush=True)
    stop = args.pacer.stop

    def evaluate(key, case, repeat):
        """在当前配置下完成一道题的一轮试验。"""
        return run_unit(key, case, repeat, args=args, plans=plans, variants=variants,
                        run_id=run_id, config_sha=config_sha, stop=stop)

    try:
        run_pending(checkpoint, tasks, evaluate, args.workers, stop)
        outputs, record_count, summary_count = publish_batch(
            checkpoint, tasks, settings=settings, run_id=run_id, config_sha=config_sha,
            workers=args.workers, runs_dir=args.runs_dir, resume=bool(args.resume), archive_dir=args.archive_dir,
        )
    except BillingUnavailable as exc:
        print(f"{exc}，评测暂停。已保存 {len(checkpoint.units)}/{len(tasks)} 个题目轮次。"
              f"额度恢复后使用 --resume {run_id} 继续。")
        return 2
    except KeyboardInterrupt:
        print(f"\n已保存 {len(checkpoint.units)}/{len(tasks)} 个题目轮次。使用 --resume {run_id} 继续。")
        return 130

    print("\n=== 产物 ===")
    for name, path in outputs.items():
        print(f"{name}: {path}")
    print(f"\n记录数={record_count} 分组数={summary_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
