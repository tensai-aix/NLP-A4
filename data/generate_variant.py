"""构造第二个确定性企业库，绝不覆盖已有数据库。"""

import sqlite3
from pathlib import Path

from .database import department_rows, employee_rows

TARGET = Path(__file__).with_name("enterprise_b.db")


def populate(conn):
    """构造人数不均、并列工资、缺季和零分母样本。保留原员工姓名和编号。"""
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(TARGET.with_name("schema.sql").read_text(encoding="utf-8"))
    managers = {1: 103, 2: 106, 3: 112, 4: 115, 5: 118}
    for i, name, _, city in department_rows():
        conn.execute("INSERT INTO departments VALUES (?,?,?,?)", (i, name, managers[i], city))
    # 5 个部门人数分别为 9、11、12、13、15。最高两名、第五与第六名同薪。
    units = [1]*5 + [2]*7 + [3]*8 + [4]*9 + [5]*11
    special = {101: 19300, 102: 19450, 105: 19400, 106: 24000, 107: 28000,
               116: 60000, 120: 60000, 111: 55000, 125: 52000, 110: 50000, 142: 50000}
    staff = list(employee_rows()) + [
        (i, f"同事{i}", dept, None, None, f"{2018+i%7}-04-01")
        for i, dept in enumerate(units, 121)]
    for i, name, dept, _, _, date in staff:
        manager = i == managers[dept]
        role = "部门经理" if manager else (None if i % 13 == 0 else ("工程师" if i % 2 else "专员"))
        pay = special.get(i, 16000 + (i * 3821) % 27000)
        conn.execute("INSERT INTO employees VALUES (?,?,?,?,?,?)", (i, name, dept, role, pay, date))
        for quarter in (3, 4):
            if not manager and ((quarter == 3 and i % 9 == 0) or (quarter == 4 and i % 11 == 0)):
                continue
            value = 82000 + (i * 2879) % 52000
            if quarter == 4:
                value += (-16000, 0, 21000)[i % 3]
                value = {103: 190000, 105: 130000, 109: 120000, 113: 0}.get(i, value)
            count = (i * 7 + quarter) % 21
            if dept == 5 and quarter == 4:
                count = 0
            conn.execute("INSERT INTO sales_performance VALUES (?,?,?,?,?)",
                         (10*i+quarter, i, f"2024Q{quarter}", value, count))
    if conn.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("测试库外键不一致")
    conn.commit()


def create(path=TARGET):
    """只允许新建文件，避免误覆盖 A 库或已有评测基线。"""
    path = Path(path)
    path.touch(exist_ok=False)
    db = sqlite3.connect(path)
    try:
        populate(db)
    finally:
        db.close()


if __name__ == "__main__":
    create()
