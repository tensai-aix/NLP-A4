"""自动评测器测试：判分口径、用量接口、日志字段、对照结果。全部离线、不花钱。"""

import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from uuid import uuid4

from evaluation import run as ev
from evaluation.grader import (
    CORRECT, INVALID_FORMAT, NOT_OK, WRONG_ANSWER, diagnose, grade, judge_recovery, _rows_equal,
)
from evaluation.scripted import ScriptedModel
from NLP_A4.agent.faults import FaultPlan
from NLP_A4.agent.journal import append_records, compact_record
from NLP_A4.agent.__main__ import main as agent_main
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
        self.assertFalse(_rows_equal([[True]], [[1]]))

    def test_grade_four_outcomes(self):
        self.assertEqual(grade("ok", '{"rows": [[5]]}', [[5]])["status"], CORRECT)
        self.assertEqual(grade("ok", '{"rows": [[6]]}', [[5]])["status"], WRONG_ANSWER)
        self.assertEqual(grade("ok", "不是 JSON", [[5]])["status"], INVALID_FORMAT)
        self.assertEqual(grade("ok", '{"rows": [5]}', [[5]])["status"], INVALID_FORMAT)
        self.assertEqual(grade("tool_limit", "", [[5]])["status"], NOT_OK)

    def test_grade_accepts_markdown_fence(self):
        ans = '```json\n{"rows": [[5]]}\n```'
        self.assertTrue(grade("ok", ans, [[5]])["correct"])

    def test_recovery_requires_trigger_and_success(self):
        graded = {"correct": True}
        failed = {"fault_kind": "timeout_once", "error_type": "timeout", "action": "ask_model"}
        success = {"action": "accept"}
        self.assertFalse(judge_recovery("clean", {"triggered": False}, graded, "ok", steps=[])["applicable"])
        self.assertFalse(judge_recovery("timeout_once", {"triggered": False}, graded, "ok", steps=[])["recovered"])
        self.assertFalse(judge_recovery("timeout_once", {"triggered": True}, graded, "ok",
                                        steps=[success, failed])["recovered"])
        self.assertTrue(judge_recovery("timeout_once", {"triggered": True}, graded, "ok",
                                       steps=[failed, success])["recovered"])

    def test_diagnostics_distinguish_wrong_query_from_wrong_answer(self):
        """查询成功、查对和答对分别验证，截断结果无法作为完整证据。"""
        graded = grade("ok", '{"rows": [[6]]}', [[5]])
        for rows, truncated, expected in (
            ([[6]], False, "no_matching_query_rows"),
            ([[5]], True, "no_matching_query_rows"),
            ([[5]], False, "answer_mismatch_with_evidence"),
        ):
            with self.subTest(rows=rows, truncated=truncated):
                step = {"attempt": 1, "action": "accept", "feedback": json.dumps({"data": {
                    "rows": rows, "truncated": truncated,
                }})}
                result = diagnose([step], graded, "ok")
                self.assertTrue(result["query_succeeded"])
                self.assertEqual(result["failure_stage"], expected)
                self.assertEqual(result["query_rows_matched"], rows == [[5]] and not truncated)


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
        """模拟接口省略 usage，验证会记为未知用量。"""
        response = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "dummy"}, clear=True), \
             patch("NLP_A4.agent.model.urlopen", return_value=response):
            model = ChatModel()
            model([], [])
        self.assertEqual(model.usage_snapshot()["calls"], 1)
        self.assertEqual(model.usage_snapshot()["missing_usage_calls"], 1)

    def test_cache_cost_requires_reported_cache_split(self):
        """接口报告的缓存命中、未命中分别按单价计算。"""
        payload = {"choices": [{"message": {"content": "ok"}}], "usage": {
            "prompt_tokens": 1000, "completion_tokens": 500,
            "prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 200,
        }}
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "dummy"}, clear=True), \
             patch("NLP_A4.agent.model.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())):
            model = ChatModel()
            model([], [])
        usage = model.usage_snapshot()
        self.assertEqual(usage["total_tokens"], 1500)
        self.assertEqual(usage["prompt_cache_hit_tokens"], 800)
        self.assertEqual(usage["prompt_cache_miss_tokens"], 200)
        prices = dict(live=True, price_in=1, price_out=2, price_in_cache_hit=0.5)
        self.assertAlmostEqual(ev.estimate_cost(usage, **prices), 0.0016)
        self.assertIsNone(ev.estimate_cost({**usage, "missing_cache_usage_calls": 1}, **prices))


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
        self.assertTrue(rec["model_steps"][0]["reply"]["tool_calls"])
        self.assertEqual(rec["model_steps"][1]["tool_messages"][0]["content"], rec["steps"][0]["feedback"])
        started_at = datetime.fromisoformat(rec["started_at"])
        finished_at = datetime.fromisoformat(rec["finished_at"])
        for step in [*rec["steps"], *rec["model_steps"]]:
            start = datetime.fromisoformat(step["started_at"])
            end = datetime.fromisoformat(step["finished_at"])
            self.assertEqual(start.utcoffset(), timedelta(0))
            self.assertTrue(started_at <= start <= end <= finished_at)
            self.assertGreaterEqual(step["elapsed_ms"], 0)

    def test_custom_column_fault_and_successful_injection_are_distinct(self):
        """自定义字段确实不存在才进入恢复率分母。"""
        case = {**CASE, "reference_sql": "SELECT COUNT(*) AS department_count FROM departments"}
        for column, expected in (("department_cuont", True), ("department_count", False)):
            with self.subTest(column=column):
                rec = ev.run_trial(
                    case=case, strategy="bounded", fault="unknown_column_once", mode="scripted",
                    max_turns=5, max_tool_calls=4, run_id="test", db_path=DB,
                    fault_plan=FaultPlan("unknown_column_once", config={"column": column}),
                )
                self.assertTrue(rec["grade"]["correct"])
                self.assertTrue(rec["recovery"]["injected"])
                self.assertEqual(rec["recovery"]["triggered"], expected)
                self.assertEqual(rec["recovery"]["recovered"], expected)

    def test_model_api_failure_is_recorded_and_cost_remains_unknown(self):
        """模型接口故障应保留试验记录，缺失用量不能计为零成本。"""
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "dummy"}, clear=True), \
             patch("NLP_A4.agent.model.urlopen", side_effect=URLError("timeout")):
            rec = ev.run_trial(
                case=CASE, strategy="bounded", fault="clean", mode="live",
                max_turns=5, max_tool_calls=4, run_id="test", db_path=DB,
            )
        self.assertEqual(rec["result"]["status"], "model_error")
        self.assertEqual(rec["result"]["tool_attempts"], 0)
        self.assertEqual(rec["usage"]["missing_usage_calls"], 1)
        self.assertIn("finished_at", rec["model_steps"][0])
        summary, = ev.summarize([rec], price_in=1, price_out=2)
        self.assertEqual(summary["model_errors"], 1)
        self.assertIsNone(summary["cost_cny"])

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

    def test_bounded_can_use_second_repair_under_same_global_budget(self):
        """只有允许修正两次的配置能从两次参数错误中恢复。"""

        class NeedsTwoRepairs(ScriptedModel):
            def __call__(self, messages, tools):
                """首次修正时再产生一次参数错误。"""
                reply = super().__call__(messages, tools)
                if self.usage["calls"] == 2:
                    reply["tool_calls"][0]["function"]["arguments"] = '{"sql": false}'
                return reply

        for cap in (0, 1, 2):
            with self.subTest(cap=cap), patch.object(ev, "make_model", return_value=NeedsTwoRepairs(CASE)):
                row = ev.run_trial(case=CASE, strategy="bounded", fault="invalid_args_once", mode="scripted",
                                   max_turns=5, max_tool_calls=4, max_repairs=cap, run_id="test", db_path=DB)
                self.assertEqual(row["grade"]["correct"], cap == 2)
                self.assertEqual(sum(step["action"] == "ask_model" for step in row["steps"]), cap)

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
        directory = ev.ROOT / f".evaluation-test-{uuid4().hex}"
        directory.mkdir()
        self.addCleanup(directory.rmdir)
        for name in ("eval.jsonl", "summary.json", "summary.csv"):
            self.addCleanup((directory / name).unlink, missing_ok=True)
        paths = ev.write_outputs(recs, summaries, runs_dir=directory)
        for path in paths.values():
            self.assertTrue(Path(path).exists(), path)
        next_records = self._run_matrix(["timeout_once"], ["bounded"])
        next_records[0]["run_id"] = "second"
        next_summary = ev.summarize(next_records, price_in=0, price_out=0)
        self.assertEqual(ev.write_outputs(next_records, next_summary, runs_dir=directory), paths)
        with open(paths["jsonl"], encoding="utf-8") as f:
            written = [json.loads(line) for line in f]
        self.assertEqual(written, [compact_record(record) for record in recs + next_records])
        self.assertNotIn("feedback", written[1]["steps"][0])
        self.assertEqual(written[1]["fault"]["kind"], "timeout_once")
        self.assertTrue(written[1]["fault"]["recovered"])
        self.assertNotIn("reply", written[1]["model_steps"][0])
        self.assertEqual(json.loads(Path(paths["summary_json"]).read_text(encoding="utf-8")), next_summary)

    def test_cli_questions_and_evaluation_share_the_same_jsonl(self):
        """验证普通交互无需 trace 就会逐问落盘，并与评测共用文件。"""
        directory = ev.ROOT / f".evaluation-test-{uuid4().hex}"
        directory.mkdir()
        self.addCleanup(directory.rmdir)
        for name in ("eval.jsonl", "summary.json", "summary.csv"):
            self.addCleanup((directory / name).unlink, missing_ok=True)
        log_path = directory / "eval.jsonl"
        questions = ["Question one", "Question two"]
        with patch("sys.argv", ["agent", "--log-file", str(log_path)]), \
             patch("NLP_A4.agent.__main__.ChatModel", return_value=DemoModel(start_with_error=False)), \
             patch("builtins.input", side_effect=[*questions, EOFError]), redirect_stdout(io.StringIO()):
            self.assertEqual(agent_main(), 0)

        recs = self._run_matrix(["clean"], ["typed"])
        ev.write_outputs(recs, ev.summarize(recs, price_in=None, price_out=None), runs_dir=directory)
        first, second, trial = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        for record, question in zip((first, second), questions):
            self.assertEqual(record["source"], "qa")
            self.assertEqual(record["mode"], "interactive")
            self.assertEqual(record["question"], question)
            self.assertEqual(record["result"]["model_turns"], 2)
            self.assertEqual(record["result"]["status"], "ok")
            self.assertEqual(len(record["model_steps"]), 2)
            self.assertNotIn("grade", record)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(trial["source"], "evaluation")
        self.assertTrue(trial["grade"]["correct"])


class BatchRunnerTests(unittest.TestCase):
    def setUp(self):
        """使用独立测试目录以保留原有实验数据。"""
        self.directory = ev.ROOT / f".evaluation-test-{uuid4().hex}"
        self.directory.mkdir()
        self.addCleanup(self._remove_outputs)
        self.arguments = ["--runs-dir", str(self.directory), "--faults", "invalid_args_once"]

    def _remove_outputs(self):
        """清理本用例产生的文件。"""
        for item in self.directory.iterdir():
            item.unlink()
        self.directory.rmdir()

    def _read(self, name):
        """读取测试生成的 UTF-8 文件。"""
        return (self.directory / name).read_text(encoding="utf-8")

    def test_parallel_pairing_and_repair_sweep(self):
        """共享响应、分组统计与实际请求数在并发下保持一致。"""
        with redirect_stdout(io.StringIO()):
            self.assertEqual(ev.main([*self.arguments, "--question-ids", "Q01", "--repeat", "2",
                                      "--workers", "2", "--repair-limits", "0,1,2", "--paired-first-call"]), 0)
        logs = [json.loads(line) for line in self._read("eval.jsonl").splitlines()]
        self.assertEqual(len(logs), 10)
        self.assertEqual(len({row["trial_id"] for row in logs}), 10)
        for repeat in (1, 2):
            self.assertEqual(len({row["paired_first_call"]["response_sha256"] for row in logs
                                  if row["repeat"] == repeat}), 1)
        groups = json.loads(self._read("summary.json"))
        self.assertEqual(len(groups), 5)
        bounded = {row["max_repairs"]: row for row in groups if row["strategy"] == "bounded"}
        self.assertEqual([bounded[cap]["correct"] for cap in (0, 1, 2)], [0, 2, 2])
        self.assertEqual(bounded[1]["paired_vs_baseline"]["wins"], 2)
        self.assertEqual(bounded[1]["evidence_recovery_rate"], 1.0)
        experiment = groups[0]["experiment"]
        self.assertEqual(experiment["shared_usage"]["calls"], 2)
        self.assertEqual(experiment["provider_usage"]["calls"], sum(row["model_calls"] for row in groups) - 8)

    def test_resume_skips_completed_question_and_recovers_torn_checkpoint(self):
        """中断后只重跑未完成的题目，配置不匹配时直接拒绝。"""
        arguments = [*self.arguments, "--limit", "2", "--strategies", "bounded"]
        real_run_unit = ev.run_unit

        def interrupt_second(key, case, repeat, **kwargs):
            """第一题写完断点后模拟临时中断。"""
            if case["id"] == "Q02":
                raise KeyboardInterrupt
            return real_run_unit(key, case, repeat, **kwargs)

        with redirect_stdout(io.StringIO()), patch.object(ev, "run_unit", side_effect=interrupt_second):
            self.assertEqual(ev.main(arguments), 130)
        checkpoint, = self.directory.glob(".checkpoint_*.jsonl")
        run_id = checkpoint.stem.removeprefix(".checkpoint_")
        with checkpoint.open("ab") as stream:
            stream.write(b'{"key": incomplete')
        with self.assertRaises(SystemExit) as stopped:
            ev.main([*arguments, "--resume", run_id, "--max-repairs", "0"])
        self.assertEqual(stopped.exception.code, 2)
        with redirect_stdout(io.StringIO()), patch.object(ev, "run_unit", wraps=real_run_unit) as run_unit:
            self.assertEqual(ev.main([*arguments, "--resume", run_id, "--workers", "2"]), 0)
            self.assertEqual([call.args[1]["id"] for call in run_unit.call_args_list], ["Q02"])
        self.assertFalse(checkpoint.exists())
        logs = [json.loads(line) for line in self._read("eval.jsonl").splitlines()]
        self.assertEqual([(row["run_id"], row["question_id"]) for row in logs], [(run_id, "Q01"), (run_id, "Q02")])

    def test_resume_after_interrupted_publication_does_not_duplicate_trials(self):
        """正式日志只写入半批时，续跑补写缺少的记录。"""
        arguments = [*self.arguments, "--limit", "2", "--strategies", "bounded"]

        def interrupt_publication(records, summaries, *, runs_dir):
            """写入一条完整记录和一条残缺记录后模拟中断。"""
            log_path = runs_dir / "eval.jsonl"
            append_records(log_path, records[:1])
            with log_path.open("ab") as stream:
                stream.write(b'{"trial_id":')
            raise KeyboardInterrupt

        with redirect_stdout(io.StringIO()), patch.object(ev, "write_outputs", side_effect=interrupt_publication):
            self.assertEqual(ev.main(arguments), 130)
        checkpoint, = self.directory.glob(".checkpoint_*.jsonl")
        run_id = checkpoint.stem.removeprefix(".checkpoint_")
        with redirect_stdout(io.StringIO()), patch.object(ev, "run_unit", wraps=ev.run_unit) as run_unit:
            self.assertEqual(ev.main([*arguments, "--resume", run_id]), 0)
            run_unit.assert_not_called()
        logs = [json.loads(line) for line in self._read("eval.jsonl").splitlines()]
        self.assertEqual([row["question_id"] for row in logs], ["Q01", "Q02"])
        self.assertEqual(json.loads(self._read("summary.json"))[0]["trials"], 2)


if __name__ == "__main__":
    unittest.main()
