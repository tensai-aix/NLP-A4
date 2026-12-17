"""用 Python 直接计算留出集答案，独立于题库中的参考 SQL。"""

import json
import sqlite3
import statistics
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def compute(path):
    """从三个原始表读取记录，再用分组、排序及集合操作核对 50 个业务定义。"""
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row

        def table(name):
            """三个表均按主键读取，排序和业务计算在内存完成。"""
            return [SimpleNamespace(**dict(r)) for r in db.execute(f"SELECT * FROM {name} ORDER BY 1")]

        depts, staff, sales = map(table, ("departments", "employees", "sales_performance"))
    e = {x.emp_id: x for x in staff}
    d = {x.dept_id: x for x in depts}
    cities = sorted({x.location for x in depts})
    units = {x.dept_id: [p for p in staff if p.dept_id == x.dept_id] for x in depts}
    groups = [(x.dept_name, units[x.dept_id]) for x in depts]
    city = {c: [x for x in staff if d[x.dept_id].location == c] for c in cities}
    for x in staff:
        x.boss = e[d[x.dept_id].manager_id]
        x.month = int(x.hire_date[5:7])
    a, b = [{s.emp_id: s for s in sales if s.quarter == q} for q in ("2024Q3", "2024Q4")]
    quarters = [("2024Q3", a), ("2024Q4", b)]
    pairs = list(combinations(staff, 2))
    present = sorted(a.keys() & b.keys())
    delta = {i: b[i].sales_amount-a[i].sales_amount for i in present}
    top = sorted(b, key=lambda i: (-b[i].sales_amount, i))
    pay = sorted(staff, key=lambda p: (-p.salary, -p.emp_id))

    def ratio(x, y, digits=2):
        """按题意处理零分母和四舍五入。"""
        from decimal import Decimal, ROUND_HALF_UP
        return float((Decimal(x)/Decimal(y)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)) if y else None

    def q4(group):
        """保留组内第四季度有记录的员工。"""
        return [b[x.emp_id] for x in group if x.emp_id in b]

    missing = sum(x.job_title is None for x in staff)
    half = sum(x.month <= 6 for x in staff)
    yield [[missing, len(staff)-missing]]
    yield [[x.dept_id, x.dept_name, len({p.job_title for p in units[x.dept_id] if p.job_title})] for x in depts]
    yield [[i, p.emp_name] for i, p in e.items() if i % 2 == 0 and p.salary >= 25000]
    yield [[p.emp_name, p.salary] for p in sorted(staff, key=lambda x: x.salary)
           if 101 <= p.emp_id <= 115 and p.salary < 27000 and p is not p.boss]
    yield [[m, sum(p.month == m for p in staff)] for m in sorted({p.month for p in staff})]
    yield [[n, lo, hi] for n, g in groups if (lo := min(p.hire_date for p in g)) != (hi := max(p.hire_date for p in g))]
    yield [[k, sum(len(p.emp_name) == k for p in staff)] for k in sorted({len(p.emp_name) for p in staff})]
    yield [[sum(p.salary for p in staff if lo < p.salary <= hi) for lo, hi in [(0, 24000), (24000, 28000), (28000, 10**9)]]]
    yield [[i, p.emp_name, d[p.dept_id].dept_name] for i, p in e.items() if p.job_title is None]
    yield [[half, len(staff)-half]]
    yield [[c, sum(p.salary for p in g if p is p.boss)] for c,g in city.items() if len({p.dept_id for p in g})>=2]
    yield [[x.dept_name, e[x.manager_id].emp_name, sum(p.salary>p.boss.salary for p in units[x.dept_id])]
           for x in sorted(depts, key=lambda x: x.manager_id)]
    yield [[p.emp_name,p.boss.emp_name] for p in staff if p.hire_date>p.boss.hire_date and p.salary<p.boss.salary]
    yield [[c,len(g),max(g)] for c,h in city.items() if (g:=[p.salary for p in h if p is not p.boss])]
    yield [[d[p.dept_id].dept_name,p.emp_id,q.emp_id,abs(p.salary-q.salary)] for p,q in pairs
           if p.dept_id==q.dept_id and abs(p.salary-q.salary)<=3000][:8]
    yield [[p.emp_id,q.emp_id,abs(p.salary-q.salary)] for p,q in pairs
           if p.dept_id!=q.dept_id and abs(p.salary-q.salary)<=150]
    yield [[n,g[0].emp_id] for n,g in groups if g[0] is g[0].boss]
    yield [[i,p.emp_name] for i,p in e.items() if p.dept_id!=e[101].dept_id and d[p.dept_id].location==d[e[101].dept_id].location]
    yield [[n,g[0].boss.salary,int(g[0].boss.salary==max(p.salary for p in g))] for n,g in groups]
    yield [[n,sum(p is not p.boss and p.hire_date[:4]==p.boss.hire_date[:4] for p in g)] for n,g in groups]
    yield [[q,len(g),len(staff)-len(g)] for q,g in quarters]
    yield [[e[i].emp_name,a[i].sales_amount] for i in sorted(a.keys()-b.keys())]
    yield [[n,sum(p.emp_id not in a for p in g),sum(p.emp_id not in b for p in g)] for n,g in groups]
    yield [[e[i].emp_name,delta[i]] for i in sorted(present,key=delta.get) if delta[i]<=0]
    yield [[sum(v>0 for v in delta.values()),sum(v==0 for v in delta.values()),sum(v<0 for v in delta.values())]]
    yield [[q,*(sum(s.sales_amount==v for s in g.values()) for v in [120000,130000])] for q,g in quarters]
    yield [[n,sum(s.client_count==0 for s in q4(g))] for n,g in groups]
    yield [[i,b[i].sales_amount,ratio(b[i].sales_amount,b[i].client_count)] for i in top[:5]]
    yield [[c,sum(a[i].sales_amount for i in ids),max(a[i].client_count for i in ids)]
           for c,g in city.items() if (ids:=[p.emp_id for p in g if p.emp_id in a])]
    yield [[q,sum(s.sales_amount for s in ms),sum(s.client_count for s in ms)]
           for q,g in quarters if (ms:=[s for i,s in g.items() if e[i] is e[i].boss])]
    yield [[n,p.emp_name,p.hire_date] for n,g in groups
           if (p:=max((x for x in g if x is not x.boss), key=lambda x:(x.hire_date,x.emp_id)))]
    yield [[k,p.emp_id,p.salary] for k,p in enumerate(pay[3:6],4)]
    yield [[v,sum(p.salary==v for p in staff)] for v in sorted({p.salary for p in staff},reverse=True)[:2]]
    yield [[role,p.emp_name,p.salary] for role in sorted({p.job_title for p in staff if p.job_title})
           if (p:=min((x for x in staff if x.job_title==role),key=lambda x:x.salary))]
    yield [[p.emp_id,p.salary,sum(x.salary for x in staff[:k])] for k,p in enumerate(staff[:5],1)]
    yield [[n,v[-2]-v[1]] for n,g in groups if (v:=sorted(p.salary for p in g))]
    yield [[c,p.emp_name,p.hire_date] for c,g in city.items() if (p:=min(g,key=lambda x:x.hire_date))]
    yield [[i,b[i].sales_amount,b[top[k-1]].sales_amount-b[i].sales_amount if k else None] for k,i in enumerate(top[:4])]
    yield [[q,sum(g[i].sales_amount for i in sorted(g,key=lambda i:(-g[i].client_count,i))[:3])] for q,g in quarters]
    yield [[n,s.emp_id,s.client_count] for n,g in groups if (s:=min(q4(g),key=lambda x:(x.client_count,-x.emp_id)))]
    yield [[n,statistics.median(p.salary for p in g if p is not p.boss)] for n,g in groups]
    yield [[n,ratio(100*max(p.salary for p in g),sum(p.salary for p in g))] for n,g in groups]
    yield [[n,c,ratio(sum(s.sales_amount for s in q4(g)),c,3)] for n,g in groups
           for c in [sum(s.client_count for s in q4(g))]]
    yield [[c,ratio(100*sum(p is p.boss for p in g),len(g))] for c,g in city.items()]
    yield [[n,sum(2*x>max(v)+min(v) for x in v)] for n,g in groups if (v:=[p.salary for p in g])]
    yield [[n,sum(s.sales_amount>b[g[0].boss.emp_id].sales_amount for s in q4(g))] for n,g in groups]
    yield [[n,-sum(delta[i] for i in ids)] for n,g in groups if (ids:=[p.emp_id for p in g if p.emp_id in delta])]
    salary_mean = statistics.mean(p.salary for p in staff)
    sales_mean = statistics.mean(s.sales_amount for s in b.values())
    yield [[sum(e[i].salary>salary_mean and s.sales_amount<sales_mean for i,s in b.items())]]
    totals = [(n,sum(s.client_count for s in q4(g))) for n,g in groups]
    yield [[n,ratio(100*c,sum(t for _,t in totals))] for n,c in sorted(totals,key=lambda t:-t[1])]
    counts = []
    for n,g in groups:
        pro = q4(g)
        avg = statistics.mean(s.sales_amount for s in pro)
        clients = statistics.mean(s.client_count for s in pro)
        counts.append([n,sum(s.sales_amount>=avg and s.client_count>=clients for s in pro),len(pro)])
    yield counts


@pytest.mark.parametrize("db,field", [("enterprise.db","expected_rows"),("enterprise_b.db","expected_variant_rows")])
def test_independent_answers(db, field):
    """对两库的预期答案、参考 SQL 及独立计算结果逐项核对。"""
    from sql_query_executor import SQLQueryExecutor
    path = ROOT / "data" / db
    executor = SQLQueryExecutor(path)
    cases = json.loads((ROOT/"tests/holdout_questions.json").read_text(encoding="utf8"))
    answers = list(compute(path))
    assert len(answers)==len(cases)==50
    for case, answer in zip(cases, answers):
        result = executor.execute({"sql":case["reference_sql"]})
        assert not result.is_error and not result.data["truncated"], case["id"]
        assert answer == case[field] == result.data["rows"], case["id"]
        assert case["expected_rows"] != case["expected_variant_rows"], case["id"]
