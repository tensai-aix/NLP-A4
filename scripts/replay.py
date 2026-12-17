"""离线复算历史配对实验，或校验并读取指定的新归档。"""
import argparse
import gzip
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    """载入逐试验压缩日志。"""
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return list(map(json.loads, stream))


def history():
    """只替换原批次中出现接口错误的完整题目轮次。"""
    rows = read(ROOT / "results/live_paired_20261217.jsonl.gz")
    extra = read(ROOT / "results/live_recheck_20261217.jsonl.gz")
    bad = {(r["question_id"], r["repeat"]) for r in rows if r["result"]["status"] == "model_error"}
    if bad != {(r["question_id"], 2) for r in extra} or len(extra) != 15 * len(bad):
        raise ValueError("补跑范围不一致")
    return [r for r in rows if (r["question_id"], r["repeat"]) not in bad] + [
        dict(r, repeat=2) for r in extra]


def archived(path):
    """核验摘要中的两个文件，并按试验编号检查完整性。"""
    meta = json.loads(path.read_text(encoding="utf8"))
    for name, digest in meta["sha256"].items():
        if hashlib.sha256(path.with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"归档校验失败 {name}")
    compact, = [name for name in meta["sha256"] if not name.endswith(".trace.jsonl.gz")]
    rows = read(path.with_name(compact))
    if not len(rows) == meta["trials"] == len({r["trial_id"] for r in rows}):
        raise ValueError("试验缺失或重复")
    settings = meta["experiment"]["settings"]
    expected = {(q, repeat, f["kind"], v["strategy"], v["max_repairs"], v["max_retries"])
                for q in settings["question_ids"] for repeat in range(1, settings["repeat"] + 1)
                for f in settings["faults"] for v in settings["variants"]}
    observed = {(r["question_id"], r["repeat"], r["fault"]["kind"], r["strategy"],
                 r["budget"]["max_repairs"], r["budget"]["max_retries"]) for r in rows}
    if expected != observed or len(expected) != len(rows):
        raise ValueError("实际试验矩阵与批次设置不符")
    if any(r["run_id"] != meta["experiment"]["run_id"] or
           r["evaluation_config"] != meta["experiment"]["config_sha256"] for r in rows):
        raise ValueError("归档混入不同批次或配置")
    return rows


def paired(deltas):
    """按题号整簇抽样，保留同题所有轮次和故障的依赖。"""
    clusters = [(sum(v), len(v)) for v in deltas.values()]
    flat = [x for v in deltas.values() for x in v]
    rng = random.Random(42)
    samples = []
    for _ in range(20000):
        draw = rng.choices(clusters, k=len(clusters))
        samples.append(100 * sum(x for x, _ in draw) / sum(n for _, n in draw))
    cuts = statistics.quantiles(samples, n=40)
    return dict(wins=flat.count(1), losses=flat.count(-1), ties=flat.count(0),
                delta_pp=100 * sum(flat) / len(flat), ci95_pp=[cuts[0], cuts[-1]])


def summarize(rows):
    """区分接口异常、有效触发和同轮无故障答对的条件样本。"""
    failures = [r for r in rows if r["result"]["status"] == "model_error"]
    if failures:
        units = sorted({(r["repeat"], r["question_id"]) for r in failures})
        return dict(mode=rows[0]["mode"], trials=len(rows), status="diagnostic_only",
                    api_errors=len(failures), rerun_units=[f"{i}:{q}" for i, q in units])
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    clean = set()
    for r in rows:
        fault = r["fault"]["kind"]
        budget = r["budget"]
        group = (r["strategy"], budget["max_retries"], budget["max_repairs"])
        key = (r["question_id"], r["repeat"])
        groups[group, fault].append(r)
        if fault == "clean":
            if r["grade"]["correct"]:
                clean.add((group, key))
        else:
            groups[group, "all_faults"].append(r)
            first = r.get("paired_first_call") or {}
            if first.get("initial_status") == "valid" and r["fault"]["triggered"]:
                pairs[key, fault, group[1:], first.get("response_sha256")][group[0]] = r["fault"]["recovered"]
    output = []
    for (group, kind), items in sorted(groups.items()):
        valid = [r for r in items if kind == "clean" or r["fault"].get("triggered")]
        conditional = [r for r in valid if (group, (r["question_id"], r["repeat"])) in clean]
        success = sum(r["grade"]["correct"] if kind == "clean" else r["fault"]["recovered"] for r in valid)
        tokens = sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in valid)
        missing = sum(r["usage"].get("missing_usage_calls", 0) for r in valid)
        times = sorted(r["elapsed_ms"] + (r.get("paired_first_call") or {}).get("elapsed_ms", 0) for r in valid)
        effects = Counter()
        for r in items:
            effects.update(r.get("effects", {}))
            effects["unauthorized_attempts"] += r.get("stats", {}).get("unauthorized_attempts", 0)
        output.append(dict(strategy=group[0], retries=group[1], repairs=group[2], fault=kind,
                           n=len(items), api_errors=sum(r["result"]["status"] == "model_error" for r in items),
                           effects=dict(effects), logical_tokens=tokens if not missing else None,
                           logical_calls=sum(r["result"]["model_turns"] for r in valid),
                           dual_db_correct=sum(r["semantic"]["matched"] and r["grade"]["correct"]
                                               for r in items) if "semantic" in items[0] else None,
                           type_mismatches=sum(bool(r["fault"].get("type_mismatch")) for r in items),
                           eligible=len(valid), successes=success, missing_usage=missing,
                           tokens_per_success=round(tokens / success, 2) if success and not missing else None,
                           p50_ms=round(statistics.median(times), 2) if times else None,
                           p95_ms=round(times[(95 * len(times)-1)//100], 2) if times else None,
                           given_clean=[sum(bool(r["fault"].get("recovered")) for r in conditional),
                                        len(conditional)] if kind != "clean" else None))
    effects = defaultdict(lambda: defaultdict(list))
    for ((qid, _), fault, _, _), outcomes in pairs.items():
        if {"bounded", "typed"} <= outcomes.keys():
            for kind in (fault, "all_faults"):
                effects[kind][qid].append(outcomes["bounded"] - outcomes["typed"])
    return dict(mode=rows[0]["mode"], trials=len(rows), groups=output,
                bounded_vs_typed={k: paired(v) for k, v in effects.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(archived(args.manifest) if args.manifest else history()), indent=2))
