# NLP A4

企业 SQL Agent。使用 Python 3.10+，通过只读 SQL 查询 SQLite 数据库。

## 启动

在项目根目录打开 PowerShell：

```powershell
.\NLP_A4.ps1 --demo --trace
.\NLP_A4.ps1
.\NLP_A4.ps1 --question "各部门分别有多少名员工？"
```

三条命令分别运行离线演示、进入交互模式和执行单次问答。交互模式下，在 `NLP_A4>` 输入问题并回车，按 Ctrl+C 退出。真实问答默认使用 DeepSeek，新环境可参照 [.env.example](.env.example) 配置。

## 重要参数

| 参数 | 用途 |
| --- | --- |
| `--demo` | 运行固定的离线演示。 |
| `--question "问题"` | 回答一个问题后退出。与 `--demo` 二选一，两者都省略时进入交互模式。 |
| `--db "路径"` | 指定 SQLite 文件，默认查找项目自带的 `data/enterprise.db`。 |
| `--max-turns N` | 限制每个问题的模型调用轮次，默认 5。 |
| `--max-tool-calls N` | 限制每个问题的工具尝试次数，默认 4。自动重试和参数校验失败均计入。 |
| `--strategy` | 选择 `retry`、`typed` 或 `bounded`，默认 `typed`。 |
| `--trace` | 以 JSON 输出答案、工具反馈和运行统计。 |
| `--fault` | 选择 `clean`、`timeout_once`、`rate_limit_once`、`invalid_args_once` 或 `timeout_always`。 |
| `--fault-target-call N` | 设置从 1 开始的触发位置，默认 1。 |
| `--help` | 查看命令帮助。 |

## 故障注入

```powershell
.\NLP_A4.ps1 --demo --trace --fault timeout_once --strategy bounded
.\NLP_A4.ps1 --demo --trace --fault invalid_args_once --strategy typed
.\NLP_A4.ps1 --demo --trace --fault timeout_always --strategy retry --max-tool-calls 3
```

每次 `MinimalAgent.run()` 创建独立的控制器。评测代码可以向 `MinimalAgent(..., fault_plan=FaultPlan("timeout_once", 1))` 传入固定计划。
超时和限流按通过参数与只读校验的调用计数；`timeout_always` 从目标位置开始持续触发。非法参数按成功解析 JSON 的 SQL 工具调用计数，将目标调用的参数替换为 `{"sql": 123}`，由执行器分类。
离线演示指定 `--fault` 后从有效 SQL 开始。要比较无故障对照，可显式传 `--fault clean`。

## 恢复思路

| 策略 | 超时和限流 | 参数或 SQL 错误 |
| --- | --- | --- |
| `retry` 原样重试 | 不请求模型，重放失败入参，直到成功或耗尽工具预算。 | 仍重放实际失败的参数。例如注入的 `{"sql": 123}` 会一直失败。 |
| `typed` 类型化反馈 | 将错误类型和可重试标记交给模型，由模型决定下一步。 | 将字段、期望类型等反馈交给模型，由模型生成新工具调用。 |
| `bounded` 有界修复 | 若执行器标记可重试，每个问题最多自动原样重试一次。 | 对可修正错误，每个问题最多给模型一次修正机会。 |

`recovery.py` 决定动作，`loop.py` 执行动作和扣减预算，`tools.py` 区分模型建议的参数与实际执行参数。原样重试跳过参数注入，执行器内部的超时和限流钩子仍生效。三种策略都保留只读校验，触发只读限制就停止。出现新错误后，先前的成功查询不能作为最终回答的依据。

`--trace` 中的 `faults` 记录故障是否触发及实际触发位置。每次工具尝试在 `steps` 中记录来源、实际参数、错误类型、恢复动作和剩余工具预算。`tool_attempts` 包含参数解析等阶段的失败，`stats.total_calls` 只统计进入 SQL 执行器的尝试。

## 架构

用户输入问题后，Agent 调用模型生成 SQL。执行器查询 SQLite，再把查询结果或错误交回模型。模型可以继续调用工具，也可以给出最终答案。

| 文件 | 职责 |
| --- | --- |
| `NLP_A4.ps1`、`NLP_A4/agent/__main__.py` | 启动、读取参数、处理交互和输出结果。 |
| `NLP_A4/agent/loop.py` | 管理模型调用、工具反馈和轮次上限。 |
| `NLP_A4/agent/faults.py`、`recovery.py` | 生成可重复故障，决定重试、修正或停止。 |
| `NLP_A4/agent/model.py`、`prompts.py` | 对接模型，提供查询规则和表结构。 |
| `NLP_A4/agent/tools.py`、`sql_query_executor.py` | 解析工具参数，校验并执行只读 SQL。 |
| `data/` | SQLite 数据库、表定义和建库脚本。 |
