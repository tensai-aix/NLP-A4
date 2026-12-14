"""保存已完成的题目轮次，以便恢复中断的批量评测。"""

import json
from pathlib import Path


class Checkpoint:
    """第一行保存配置，每个后续行保存一个完整的题目轮次。"""

    def __init__(self, path: Path, settings: dict, *, resume: bool):
        """创建或者核对断点，拒绝用另一份配置继续旧批次。"""
        self.path = path
        self.units = {}
        first = json.dumps(settings, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n"
        if resume:
            raw = path.read_bytes()
            end = raw.rfind(b"\n") + 1
            lines = raw[:end].splitlines()
            if not lines or json.loads(lines[0]) != settings:
                raise ValueError("断点配置与当前配置、题库、数据库或代码版本不同。")
            for line in lines[1:]:
                unit = json.loads(line)
                self.units[unit["key"]] = unit
            if end != len(raw):
                # 被强制中断时，末尾不完整的记录不计为已完成。
                with path.open("r+b") as stream:
                    stream.truncate(end)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(first)

    def save(self, unit: dict) -> None:
        """一次写入该题轮次的全部试验和共享请求用量。"""
        line = (json.dumps(unit, ensure_ascii=False) + "\n").encode("utf-8")
        offset = self.path.stat().st_size
        try:
            with self.path.open("ab") as stream:
                stream.write(line)
            self.units[unit["key"]] = unit
        except (KeyboardInterrupt, OSError):
            with self.path.open("r+b") as stream:
                stream.truncate(offset)
            self.units.pop(unit["key"], None)
            raise


def unpublished_records(path: Path, records: list[dict]) -> list[dict]:
    """去掉已写入正式日志的试验，避免写完后再次续跑时重复追加。"""
    if not path.is_file() or not records:
        return records
    run_id = records[0]["run_id"]
    published = set()
    with path.open("r+b") as stream:
        while line := stream.readline():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                if line.endswith(b"\n"):
                    raise
                # 续跑会补写在断电或强制中断时留下的不完整尾行。
                stream.truncate(stream.tell() - len(line))
                break
            if row.get("run_id") == run_id:
                published.add(row.get("trial_id"))
            if not line.endswith(b"\n"):
                stream.write(b"\n")
    return [row for row in records if row["trial_id"] not in published]
