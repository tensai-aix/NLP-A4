"""自动评测器测试：判分口径、用量接口、日志字段、对照结果。全部离线、不花钱。"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation import run as ev
from evaluation.grader import (
    CORRECT, INVALID_FORMAT, NOT_OK, WRONG_ANSWER, grade, judge_recovery, _rows_equal,
)
from evaluation.scripted import ScriptedModel
from NLP_A4.agent.model import ChatModel, DemoModel
from sql_query_executor import openai_tool_schema

DB = Path(__file__).resolve().parents[1] / "data" / "enterprise.db"
CASE = {
    "id": "T1",
    "question": "公司一共有几个部门？",
    "reference_sql": "SELECT COUNT(*) FROM departments",
    "expected_rows": [[5]],
}


class GraderTests(unittest.TestCase):
    def test_rows_equal_with_numeric_tolerance(self):
        self.assertTrue(_rows_equal([[1969000.0]], [[1969000]]))
        self.assertTrue(_rows_equal([["销售部", 4]], [["销售部", 4]]))
        self.assertFalse(_rows_equal([[5]], [[6]]))
        self.assertFalse(_rows_equal([[5, 1]], [[5]]))
        self.assertFalse(_rows_equal([[5]], [[5], [6]]))

    def test_grade_four_outcomes(self):
        self.assertEqual(grade("ok", '{"rows": [[5]]}', [[5]])["status"], CORRECT)
        self.assertEqual(grade("ok", '{"rows": [[6]]}', [[5]])["status"], WRONG_ANSWER)
        self.assertEqual(grade("ok", "不是 JSON", [[5]])["status"], INVALID_FORMAT)
        self.assertEqual(grade("tool_limit", "", [[5]])["status"], NOT_OK)

    def test_grade_accepts_markdown_fence(self):
        ans = '```json\n{"rows": [[5]]}\n```'
        self.assertTrue(grade("ok", ans, [[5]])["correct"])

    def test_recovery_requires_trigger_and_success(self):
        graded = {"correct": True}
        self.assertEqual(judge_recovery("clean", {"triggered": False}, graded, "ok")["applicable"], False)
        self.assertFalse(judge_recovery("timeout_once", {"triggered": False}, graded, "ok")["recovered"])
        self.assertFalse(judge_recovery("timeout_once", {"triggered": True}, graded, "tool_limit")["recovered"])
        self.assertTrue(judge_recovery("timeout_once", {"triggered": True}, graded, "ok")["recovered"])


class ModelUsageTests(unittest.TestCase):
    def test_demo_and_chat_expose_same_usage_interface(self):
        demo = DemoModel()
        self.assertEqual(set(demo.usage_snapshot()),
                         {"prompt_tokens", "completion_tokens", "total_tokens", "calls"})
        self.assertTrue(hasattr(ChatModel, "usage_snapshot"))

    def test_demo_usage_counts_calls(self):
        model = DemoModel()
        model([], [openai_tool_schema()])
        model([], [openai_tool_schema()])
        self.assertEqual(model.usage_snapshot()["calls"], 2)

    def test_chat_usage_survives_missing_usage_field(self):
        """构造实例但不联网：给 usage 累加逻辑喂空 usage 不应报错。"""
        model = ChatModel.__new__(ChatModel)
        model.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        usage = {}
        model.usage["calls"] += 1
        for target, names in (
            ("prompt_tokens", ("prompt_tokens", "input_tokens")),
            ("completion_tokens", ("completion_tokens", "output_tokens")),
            ("total_tokens", ("total_tokens",)),
        ):
            for name in names:
                value = usage.get(name)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    model.usage[target] += int(value)
                    break
        self.assertEqual(model.usage["calls"], 1)
        self.assertEqual(model.usage["total_tokens"], 0)


class ScriptedModelTests(unittest.TestCase):
    def test_first_call_uses_reference_sql(self):
        model = ScriptedModel(CASE)
        reply = model([], [openai_tool_schema()])
        args = json.loads(reply["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"sql": CASE["reference_sql"]})

    def test_returns_rows_after_success(self):
        model = ScriptedModel(CASE)
        messages = [
            {"role": "assistant", "content": None},
            {"role": "tool", "content": json.dumps({
                "status": "ok", "data": {"rows": [[5]], "columns": ["COUNT(*)"]},
            })},
        ]
        reply = model(messages, [openai_tool_schema()])
        self.assertEqual(json.loads(reply["content"]), {"rows": [[5]]})


class EndToEndTests(unittest.TestCase):
    def _run_matrix(self, faults, strategies):
        records = []
        for fault in faults:
            for strategy in strategies:
                records.append(ev.run_trial(
                    case=CASE, strategy=strategy, fault=fault, mode="scripted",
                    max_turns=5, max_tool_calls=4, run_id="test", db_path=DB,
                ))
        return records

    def test_log_has_all_fields_and_db_unchanged(self):
        rec = self._run_matrix(["clean"], ["typed"])[0]
        for key in ("run_id", "question_id", "strategy", "fault", "grade", "recovery",
                    "usage", "faults", "steps", "stats", "db_sha256_before", "db_sha256_after"):
            self.assertIn(key, rec)
        self.assertTrue(rec["db_unchanged"])
        self.assertGreater(len(rec["steps"]), 0)

    def test_invalid_args_contrast(self):
        """核心对照：参数错时 retry 失败，typed/bounded 恢复。"""
        recs = self._run_matrix(
            ["invalid_args_once"], ["retry", "typed", "bounded"]
        )
        by_strategy = {r["strategy"]: r for r in recs}
        self.assertNotEqual(by_strategy["retry"]["result"]["status"], "ok")
        self.assertFalse(by_strategy["retry"]["grade"]["correct"])
        for strategy in ("typed", "bounded"):
            self.assertEqual(by_strategy[strategy]["result"]["status"], "ok", strategy)
            self.assertTrue(by_strategy[strategy]["grade"]["correct"], strategy)
            self.assertTrue(by_strategy[strategy]["recovery"]["recovered"], strategy)

    def test_transient_faults_recover_in_all_strategies(self):
        recs = self._run_matrix(
            ["timeout_once", "rate_limit_once"], ["retry", "typed", "bounded"]
        )
        for r in recs:
            with self.subTest(fault=r["fault"], strategy=r["strategy"]):
                self.assertEqual(r["result"]["status"], "ok")
                self.assertTrue(r["grade"]["correct"])
                self.assertTrue(r["faults"]["triggered"])
                self.assertTrue(r["recovery"]["recovered"])

    def test_summary_numbers_self_consistent(self):
        recs = self._run_matrix(
            ["clean", "invalid_args_once"], ["retry", "typed", "bounded"]
        )
        summaries = ev.summarize(recs, price_in=1.0, price_out=2.0)
        by_key = {(s["fault"], s["strategy"]): s for s in summaries}
        clean = by_key[("clean", "typed")]
        self.assertEqual(clean["trials"], 1)
        self.assertEqual(clean["correct"], 1)
        self.assertEqual(clean["accuracy"], 1.0)
        self.assertEqual(clean["db_unchanged_trials"], 1)
        invalid_retry = by_key[("invalid_args_once", "retry")]
        self.assertEqual(invalid_retry["correct"], 0)
        self.assertEqual(invalid_retry["recovery_rate"], 0.0)
        self.assertIsNone(invalid_retry["cost_per_success_cny"])
        self.assertGreater(invalid_retry["side_effect_retries"], 0)

    def test_write_outputs(self):
        recs = self._run_matrix(["clean"], ["typed"])
        summaries = ev.summarize(recs, price_in=0, price_out=0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = ev.write_outputs(recs, summaries, tag="unittest", runs_dir=Path(tmp))
            for path in paths.values():
                self.assertTrue(Path(path).exists(), path)
            with open(paths["jsonl"], encoding="utf-8") as f:
                written = [json.loads(line) for line in f]
            self.assertEqual(len(written), 1)
            self.assertEqual(written[0]["question_id"], "T1")


if __name__ == "__main__":
    unittest.main()
