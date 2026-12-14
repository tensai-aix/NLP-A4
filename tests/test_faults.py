import hashlib
import json
import unittest
from pathlib import Path

from NLP_A4.agent.faults import FaultController, FaultPlan
from NLP_A4.agent.loop import MinimalAgent
from NLP_A4.agent.model import DEMO_QUESTION, DemoModel
from NLP_A4.agent.tools import execute_call
from sql_query_executor import SQLQueryExecutor


DB = Path(__file__).resolve().parents[1] / "data" / "enterprise.db"
ARGS = {"sql": "SELECT COUNT(*) FROM employees"}


class FaultTests(unittest.TestCase):
    def test_repeatable_trial_plans(self):
        cases = (
            ("clean", ["ok", "ok", "ok"]),
            ("timeout_once", ["ok", "timeout", "ok"]),
            ("rate_limit_once", ["ok", "rate_limit", "ok"]),
            ("invalid_args_once", ["ok", "invalid_args", "ok"]),
            ("timeout_always", ["ok", "timeout", "timeout"]),
        )
        for kind, expected in cases:
            with self.subTest(kind=kind):
                snapshots = []
                for _ in range(2):
                    controller = FaultController(FaultPlan(kind, 2))
                    tool = SQLQueryExecutor(DB, fault_hook=controller.executor_hook)
                    outcomes = []
                    for index in range(3):
                        call = {"id": str(index), "function": {
                            "name": tool.schema["name"], "arguments": json.dumps(ARGS),
                        }}
                        trace = {}
                        feedback, ok = execute_call(tool, call, fault_controller=controller, trace=trace)
                        result = json.loads(feedback)
                        outcomes.append("ok" if ok else result["error_type"])
                        injected = expected[index] != "ok"
                        self.assertEqual(trace["fault_kind"], kind if injected else None)
                        self.assertEqual(trace["proposed_args"], ARGS)
                        self.assertEqual(
                            trace["actual_args"], {"sql": 123} if result["error_type"] == "invalid_args" else ARGS,
                        )
                        self.assertEqual(result["retryable"], result["error_type"] in ("timeout", "rate_limit"))
                    self.assertEqual(outcomes, expected)
                    snapshots.append(controller.snapshot())
                    controller.reset()
                    self.assertFalse(controller.snapshot()["triggered"])
                    self.assertEqual(controller.snapshot()["events"], [])
                self.assertEqual(snapshots[0], snapshots[1])
                events = snapshots[0]["events"]
                self.assertEqual([event["call_index"] for event in events],
                                 [i for i, outcome in enumerate(expected, 1) if outcome != "ok"])
                for event in events:
                    self.assertEqual(event["sql_fingerprint"], hashlib.sha256(ARGS["sql"].encode()).hexdigest())

    def test_transient_fault_waits_for_a_guarded_call(self):
        controller = FaultController(FaultPlan("timeout_once"))
        tool = SQLQueryExecutor(DB, fault_hook=controller.executor_hook)
        original_hash = hashlib.sha256(DB.read_bytes()).hexdigest()
        self.assertTrue(tool.execute({"sql": 123}).is_error)
        self.assertTrue(tool.execute({"sql": "DELETE FROM employees"}).is_error)
        self.assertFalse(controller.snapshot()["triggered"])
        self.assertEqual(tool.execute(ARGS).error_type, "timeout")
        event = controller.snapshot()["events"][0]
        self.assertEqual((event["call_index"], event["eligible_index"]), (3, 1))
        self.assertFalse(tool.execute(ARGS).is_error)

        def tamper(ctx):
            return {**ctx, "sql": "DELETE FROM employees"}

        self.assertTrue(SQLQueryExecutor(DB, fault_hook=tamper).execute(ARGS).is_error)
        self.assertEqual(hashlib.sha256(DB.read_bytes()).hexdigest(), original_hash)

    def test_malformed_json_does_not_consume_invalid_args_target(self):
        controller = FaultController(FaultPlan("invalid_args_once"))
        tool = SQLQueryExecutor(DB)
        call = {"id": "test", "function": {"name": tool.schema["name"], "arguments": "{"}}
        self.assertFalse(execute_call(tool, call, fault_controller=controller)[1])
        self.assertFalse(controller.snapshot()["triggered"])
        call["function"]["arguments"] = json.dumps(ARGS)
        feedback, ok = execute_call(tool, call, fault_controller=controller)
        self.assertFalse(ok)
        self.assertEqual(json.loads(feedback)["error_type"], "invalid_args")
        self.assertTrue(execute_call(tool, call, fault_controller=controller)[1])

    def test_unknown_column_keeps_original_sql_and_triggers_once(self):
        """验证 SQLite 给出真实字段错误，尾分号和注释不影响注入。"""
        controller = FaultController(FaultPlan("unknown_column_once", 2))
        tool = SQLQueryExecutor(DB)
        args = {"sql": "WITH sample AS (SELECT 'a;b' AS label) SELECT label FROM sample; -- note ;"}
        call = {"id": "test", "function": {"name": tool.schema["name"], "arguments": json.dumps(args)}}
        self.assertTrue(execute_call(tool, call, fault_controller=controller)[1])

        trace = {}
        feedback, ok = execute_call(tool, call, fault_controller=controller, trace=trace)
        result = json.loads(feedback)
        self.assertFalse(ok)
        self.assertEqual(result["error_type"], "unknown_column")
        self.assertFalse(result["retryable"])
        self.assertEqual(trace["proposed_args"], args)
        self.assertEqual(trace["fault_kind"], "unknown_column_once")
        self.assertEqual(result["attempted_args"], trace["actual_args"])
        self.assertIn("SELECT 'a;b'", trace["actual_args"]["sql"])
        self.assertIn("no such column", result["detail"])
        event, = controller.snapshot()["events"]
        self.assertEqual(event["eligible_index"], 2)
        self.assertEqual(event["proposed_args"], args)
        self.assertEqual(event["actual_args"], trace["actual_args"])
        self.assertTrue(execute_call(tool, call, fault_controller=controller)[1])

    def test_repeated_agent_runs_isolate_state(self):
        tool = SQLQueryExecutor(DB)
        agent = MinimalAgent(DemoModel(), tool, fault_plan=FaultPlan("invalid_args_once", 2))
        for _ in range(2):
            result = agent.run(DEMO_QUESTION)
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.faults["trigger_count"], 1)
            self.assertEqual(result.steps[1]["fault_kind"], "invalid_args_once")
            self.assertEqual(result.steps[1]["actual_args"], {"sql": 123})
            self.assertIsNone(tool.fault_hook)
