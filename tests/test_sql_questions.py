"""离线校验参考查询，并支持按需给 DeepSeek 的回答判分。"""

import json
import os
import unittest
from pathlib import Path

from NLP_A4.agent.loop import MinimalAgent
from NLP_A4.agent.model import ChatModel
from sql_query_executor import SQLQueryExecutor


TEST_DIR = Path(__file__).resolve().parent
DB = TEST_DIR.parent / "data" / "enterprise.db"
CASES = json.loads((TEST_DIR / "sql_questions.json").read_text(encoding="utf-8"))


class SQLQuestionTests(unittest.TestCase):
    def test_reference_queries(self):
        """将每道题的参考 SQL 查询结果与预先保存的标准结果比对。"""
        executor = SQLQueryExecutor(DB)
        for case in CASES:
            with self.subTest(question=case["id"]):
                result = executor.execute({"sql": case["reference_sql"]})
                self.assertFalse(result.is_error, result.detail)
                self.assertFalse(result.data["truncated"])
                self.assertEqual(result.data["rows"], case["expected_rows"])

    @unittest.skipUnless(os.getenv("A4_RUN_LIVE_TESTS") == "1", "DeepSeek live tests are opt-in")
    def test_live_agent_answers(self):
        """用 DeepSeek 回答题库问题，并将 JSON 答案与标准结果比对。"""
        agent = MinimalAgent(ChatModel(), SQLQueryExecutor(DB))
        for case in CASES:
            with self.subTest(question=case["id"]):
                question = (
                    case["question"]
                    + '\n请先查询数据库，最终只输出 JSON 对象 {"rows": [[...]]}。'
                    + "每个子数组代表一行，列按问题指定的顺序，数字用 JSON 数值，不要添加 Markdown。"
                )
                result = agent.run(question)
                self.assertEqual(result.status, "ok", result.answer)
                self.assertEqual(json.loads(result.answer), {"rows": case["expected_rows"]})
