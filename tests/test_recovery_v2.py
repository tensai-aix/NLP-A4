"""回归检查历史误判、故障归因及计费暂停。"""
from unittest.mock import Mock
import gzip
import json
import sqlite3
from contextlib import closing
from urllib.error import HTTPError

import pytest
from evaluation import run
from NLP_A4.agent import model


def trial(kind, strategy="bounded", **options):
    """使用同一道脚本题隔离故障和策略的影响。"""
    return run.run_trial(case=run.load_bank(run.BANK_PATH)[0], strategy=strategy,
                         fault=kind, mode="scripted", max_turns=5, max_tool_calls=4,
                         run_id="test", **options)


@pytest.mark.parametrize("qid,repeat", [("Q30", 1), ("Q59", 2)])
def test_accidental_match(qid, repeat):
    """原库恰好答对的错误连接条件和并列排序在变体库应能被识别。"""
    batch = "live_recheck" if qid == "Q59" else "live_paired"
    with gzip.open(run.ROOT / f"results/{batch}_20261217.jsonl.gz", "rt", encoding="utf8") as stream:
        row = next(r for r in map(json.loads, stream) if r["question_id"] == qid
                   and r["repeat"] == (1 if batch == "live_recheck" else repeat) and r["fault"]["kind"] == "clean"
                   and r["strategy"] == "bounded")
    query = row["steps"][0]["actual_args"]["sql"]
    reference = next(q["reference_sql"] for q in run.load_bank(run.BANK_PATH) if q["id"] == qid)
    for db in (run.DB_PATH, run.DB_PATH.with_name("enterprise_b.db")):
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
            assert (conn.execute(query).fetchall() == conn.execute(reference).fetchall()) == (db == run.DB_PATH)


def test_mismatch():
    """参数替换导致字段错误时不能算参数故障命中。"""
    plan = run.FaultPlan("invalid_args_once", config={"args": {"sql": "SELECT miss FROM departments"}})
    outcome = trial(plan.kind, fault_plan=plan)["recovery"]
    assert outcome["type_mismatch"] and not outcome["triggered"]


def test_visible_history():
    """修复时模型只看到被损坏的参数。"""
    r = trial("model_column_once")
    history = r["model_steps"][1]["messages"]
    call = next(m for m in history if m["role"] == "assistant")["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == r["steps"][0]["actual_args"]
    assert "before_simulation" not in json.dumps(history)
    assert r["recovery"]["recovered"]


def test_retry_scope():
    """重放失败参数和重发原提议在外部参数损坏时有不同结果。"""
    assert not trial("invalid_args_once", "retry")["recovery"]["recovered"]
    assert trial("invalid_args_once", "resend")["recovery"]["recovered"]
    assert not trial("timeout_twice")["recovery"]["recovered"]
    assert trial("timeout_twice", max_retries=2)["recovery"]["recovered"]


def test_billing_stop(monkeypatch):
    """模拟首轮余额不足，停止后保留空断点且不发布成绩。"""
    calls = []
    def reject(request, timeout):
        """在本地返回计费错误。"""
        calls.append(1)
        raise HTTPError(request.full_url, 402, "test", {}, None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setattr(model, "urlopen", reject)
    checkpoint = Mock(units={})
    monkeypatch.setattr(run, "Checkpoint", lambda *args, **kw: checkpoint)
    publish = Mock()
    monkeypatch.setattr(run, "publish_batch", publish)
    code = run.main(["--mode", "live", "--question-ids", "Q01,Q02", "--workers", "1",
                     "--paired-first-call"])
    assert code == 2 and len(calls) == 1
    checkpoint.save.assert_not_called()
    publish.assert_not_called()


def test_pair_excludes_mismatch():
    """同轮最终答对也不能把注入错位当成有效恢复。"""
    plan = run.FaultPlan("invalid_args_once", config={"args": {"sql": "SELECT miss FROM departments"}})
    rows = [trial(plan.kind, name, fault_plan=plan) for name in ("bounded", "typed")]
    for row in rows:
        row.update(repeat=1, paired_first_call={"initial_status": "valid", "response_sha256": "same"})
    groups = run.summarize(rows, price_in=None, price_out=None)
    run.compare_pairs(groups, rows, ("typed", 1, 1))
    for group in groups:
        assert group["paired_vs_baseline"]["pairs"] == 0
        assert group["tokens_per_recovery"] is None


def test_diagnostic_only():
    """接口失败只生成按题号与轮次去重的补跑清单。"""
    from scripts.replay import summarize
    row = {"repeat": 2, "question_id": "H01", "result": {"status": "model_error"}, "mode": "live"}
    output = summarize([row, row])
    assert output["rerun_units"] == ["2:H01"] and "groups" not in output


def test_redaction():
    """验证嵌套授权字段不会进入归档，并保留正常的用量计数。"""
    from evaluation.audit import encode
    data = json.loads(encode({"headers": [{"Authorization": "test", "x-api-key": "example"}],
                              "access_token": "abc", "total_tokens": 314}))
    assert set(data["headers"][0].values()) == {"[REDACTED]"}
    assert data["access_token"] == "[REDACTED]" and data["total_tokens"] == 314
