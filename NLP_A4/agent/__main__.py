"""从命令行启动 SQL Agent。"""

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from sql_query_executor import SQLQueryExecutor, resolve_db

from .faults import FAULT_KINDS, FaultPlan
from .journal import DEFAULT_LOG_PATH
from .loop import MinimalAgent
from .model import ChatModel, DEMO_QUESTION, DemoModel
from .recovery import RECOVERY_STRATEGIES


def print_result(result, trace):
    """打印答案，或将完整结果以 JSON 格式输出。"""
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2) if trace else result.answer)


def run_interactive(agent, trace):
    """逐条读取独立问题，直到用户中断或标准输入关闭。"""
    print("NLP_A4 · 企业 SQL 助手（按 Ctrl+C 退出）")
    while True:
        try:
            question = input("NLP_A4> ").strip()
        except EOFError:
            print()
            return 0
        if not question:
            continue
        try:
            print_result(agent.run(question, log_mode="interactive"), trace)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"查询失败：{exc}", file=sys.stderr)


def main():
    """解析命令行参数，配置 Agent，并返回对应的退出码。"""
    parser = argparse.ArgumentParser(description="企业 SQL 查询 Agent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="离线运行固定问答和一次恢复")
    mode.add_argument("--question", help="通过支持工具调用的模型运行真实问答")
    parser.add_argument("--db", help="SQLite 数据库路径")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-tool-calls", type=int, default=4, help="每个问题的工具尝试上限")
    parser.add_argument("--max-retries", type=int, default=1, help="bounded 的自动重试上限")
    parser.add_argument("--max-repairs", type=int, default=1, help="bounded 的模型修正上限")
    parser.add_argument("--strategy", choices=RECOVERY_STRATEGIES, default="typed", help="故障恢复策略")
    parser.add_argument("--fault", choices=FAULT_KINDS, help="模拟故障类型")
    parser.add_argument("--fault-target-call", type=int, default=1, help="从 1 开始的目标调用序号")
    parser.add_argument("--fault-config", type=Path, help="自定义故障参数或字段的 JSON 文件")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH, help="追加问答日志的 JSONL 文件")
    parser.add_argument("--trace", action="store_true", help="输出工具反馈与统计")
    args = parser.parse_args()
    if args.fault_target_call < 1:
        parser.error("--fault-target-call must be positive")
    if args.fault is None and args.fault_target_call != 1:
        parser.error("--fault-target-call requires --fault")
    if args.fault_config is not None and args.fault is None:
        parser.error("--fault-config 需要同时指定 --fault")
    try:
        if args.fault_config is not None:
            fault_plan = FaultPlan.from_file(args.fault, args.fault_target_call, args.fault_config)
        else:
            fault_plan = FaultPlan(args.fault, args.fault_target_call) if args.fault else None
    except (OSError, ValueError) as exc:
        parser.error(f"故障配置无效：{exc}")

    db, temporary = resolve_db(args.db)
    try:
        model = DemoModel(start_with_error=fault_plan is None) if args.demo else ChatModel()
        agent = MinimalAgent(
            model, SQLQueryExecutor(db), max_turns=args.max_turns, fault_plan=fault_plan,
            strategy=args.strategy, max_tool_calls=args.max_tool_calls, log_path=args.log_file,
            max_retries=args.max_retries, max_repairs=args.max_repairs,
        )
        if not args.demo and args.question is None:
            return run_interactive(agent, args.trace)
        result = agent.run(
            DEMO_QUESTION if args.demo else args.question,
            log_mode="demo" if args.demo else "question",
        )
    except KeyboardInterrupt:
        print("\n已退出 NLP_A4。")
        return 130
    except KeyError as exc:
        parser.exit(2, f"缺少配置或响应字段：{exc}\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"执行失败：{exc}\n")
    finally:
        if temporary is not None:
            shutil.rmtree(temporary)

    print_result(result, args.trace)
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
