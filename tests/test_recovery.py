"""通过真实 SQLite 和离线模型验证注入后的恢复流程。"""

import json
import unittest
from pathlib import Path

from NLP_A4.agent.faults import FaultPlan
from NLP_A4.agent.loop import MinimalAgent
from NLP_A4.agent.model import DEMO_QUESTION, DemoModel
from sql_query_executor import SQLQueryExecutor


DB = Path(__file__).resolve().parents[1] / "data" / "enterprise.db"


class RecoveryTests(unittest.TestCase):
    def run_demo(self, strategy, kind, max_tool_calls=4, config=None):
        """从同一个有效查询开始，运行指定的故障和恢复策略。"""
        agent = MinimalAgent(
            DemoModel(start_with_error=False), SQLQueryExecutor(DB),
            fault_plan=FaultPlan(kind, config=config or {}),
            strategy=strategy, max_tool_calls=max_tool_calls,
        )
        return agent.run(DEMO_QUESTION)

    def test_transient_faults_recover_under_each_strategy(self):
        """验证两类瞬时故障可在三种策略下恢复，并核对实际调用数。"""
        for kind in ("timeout_once", "rate_limit_once"):
            for strategy in ("retry", "typed", "bounded"):
                with self.subTest(kind=kind, strategy=strategy):
                    result = self.run_demo(strategy, kind)
                    self.assertEqual(result.status, "ok")
                    self.assertEqual(result.answer, "公司共有 20 名员工。")
                    self.assertEqual(result.faults["trigger_count"], 1)
                    self.assertEqual(result.tool_attempts, 2)
                    self.assertEqual(result.model_turns, 3 if strategy == "typed" else 2)
                    self.assertEqual(result.steps[1]["source"], "model" if strategy == "typed" else "retry")

    def test_invalid_arguments_are_replayed_or_corrected(self):
        """验证原样重试保留被注入的非法参数，而其他策略能请求修正。"""
        plain = self.run_demo("retry", "invalid_args_once", max_tool_calls=3)
        self.assertEqual(plain.status, "tool_limit")
        self.assertEqual(plain.model_turns, 1)
        self.assertEqual(plain.faults["trigger_count"], 1)
        self.assertEqual([step["actual_args"] for step in plain.steps], [{"sql": 123}] * 3)
        for strategy in ("typed", "bounded"):
            with self.subTest(strategy=strategy):
                result = self.run_demo(strategy, "invalid_args_once")
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.steps[0]["action"], "ask_model")
                self.assertEqual(json.loads(result.steps[0]["feedback"])["attempted_args"], {"sql": 123})
                self.assertEqual(result.steps[1]["action"], "accept")

    def test_persistent_timeout_stops_at_the_right_limit(self):
        """验证持续超时受公共工具预算或有界策略自身额度限制。"""
        for strategy, status, attempts in (
            ("retry", "tool_limit", 3),
            ("typed", "tool_limit", 3),
            ("bounded", "recovery_stopped", 2),
        ):
            with self.subTest(strategy=strategy):
                result = self.run_demo(strategy, "timeout_always", max_tool_calls=3)
                self.assertEqual(result.status, status)
                self.assertEqual(result.tool_attempts, attempts)
                self.assertEqual(result.faults["trigger_count"], attempts)
                self.assertEqual(result.steps[-1]["action"], "stop")

    def test_unknown_column_retry_keeps_failed_sql_and_model_repairs(self):
        """验证原样重试不还原 SQL，模型修正可以提交新的有效查询。"""
        plain = self.run_demo("retry", "unknown_column_once", max_tool_calls=3)
        self.assertEqual(plain.status, "tool_limit")
        self.assertEqual(plain.faults["trigger_count"], 1)
        original = plain.steps[0]["proposed_args"]
        failed = plain.steps[0]["actual_args"]
        self.assertNotEqual(original, failed)
        self.assertEqual([step["actual_args"] for step in plain.steps], [failed] * 3)
        self.assertEqual([step["error_type"] for step in plain.steps], ["unknown_column"] * 3)
        for strategy in ("typed", "bounded"):
            with self.subTest(strategy=strategy):
                result = self.run_demo(strategy, "unknown_column_once")
                self.assertEqual(result.status, "ok")
                self.assertEqual(result.answer, "公司共有 20 名员工。")
                self.assertEqual(result.steps[0]["action"], "ask_model")
                self.assertEqual(result.steps[1]["actual_args"], original)

    def test_custom_invalid_arguments_preserve_payload_during_retry(self):
        """验证自定义参数完整替换工具入参，重试仍保留替换后的值。"""
        for payload in ({}, None, {"sql": False}):
            with self.subTest(payload=payload):
                result = self.run_demo(
                    "retry", "invalid_args_once", max_tool_calls=2, config={"args": payload},
                )
                self.assertEqual(result.status, "tool_limit")
                self.assertEqual([step["actual_args"] for step in result.steps], [payload] * 2)
                self.assertEqual([step["error_type"] for step in result.steps], ["invalid_args"] * 2)
                self.assertEqual(result.faults["config"], {"args": payload})

    def test_custom_column_is_quoted_and_reported_by_sqlite(self):
        """验证含空格和引号的字段名仍按单个标识符处理。"""
        name = 'wrong "column"'
        result = self.run_demo("bounded", "unknown_column_once", config={"column": name})
        step = result.steps[0]
        self.assertEqual(result.status, "ok")
        self.assertEqual(step["error_type"], "unknown_column")
        self.assertIn(name, json.loads(step["feedback"])["detail"])
        self.assertIn('"wrong ""column"""', step["actual_args"]["sql"])
        self.assertEqual(result.faults["config"], {"column": name})

    def test_later_failure_requires_a_new_successful_query(self):
        """验证故障发生前的成功查询不能让新错误被判为已恢复。"""
        call = {"id": "first", "type": "function", "function": {
            "name": "execute_sql_query", "arguments": '{"sql":"SELECT COUNT(*) FROM employees"}',
        }}
        replies = iter([
            {"tool_calls": [call]},
            {"tool_calls": [{**call, "id": "second"}]},
            {"content": "公司共有 20 名员工。"},
        ])
        agent = MinimalAgent(
            lambda messages, tools: next(replies), SQLQueryExecutor(DB),
            max_turns=3, fault_plan=FaultPlan("timeout_once", 2),
        )
        result = agent.run(DEMO_QUESTION)
        self.assertEqual(result.status, "turn_limit")
        self.assertEqual([step["action"] for step in result.steps], ["accept", "ask_model"])
