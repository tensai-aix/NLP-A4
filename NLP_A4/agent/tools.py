"""将模型的工具调用转交给 SQL 执行器。"""

import json
from copy import deepcopy

from .faults import FaultController


def execute_call(
    executor, call: dict, *, fault_controller: FaultController | None = None,
    trace: dict | None = None, previous_attempt: dict | None = None,
) -> tuple[str, bool]:
    """执行模型请求或重放上次实际入参，返回 JSON 反馈和成功标记。"""
    function = call.get("function") or {}
    if function.get("name") != executor.schema["name"]:
        return '{"status":"error","error_type":"unknown_tool"}', False
    try:
        args = json.loads(function.get("arguments", ""))
    except (TypeError, ValueError):
        return '{"status":"error","error_type":"invalid_json","hint":"Provide a JSON object with sql."}', False
    if trace is not None:
        trace["proposed_args"] = deepcopy(args)
    prior_triggers = fault_controller.trigger_count if fault_controller is not None else 0
    if previous_attempt is not None:
        # 原样重试复用失败入参，不再走参数篡改；执行器内的瞬时故障钩子仍生效。
        actual = deepcopy(previous_attempt["actual_args"])
    elif fault_controller is not None:
        actual = fault_controller.before_execute(call, args)
    else:
        actual = args
    result = executor.execute(actual)
    if trace is not None:
        trace["actual_args"] = deepcopy(actual)
        trace["fault_kind"] = (
            fault_controller.plan.kind
            if fault_controller is not None and fault_controller.trigger_count > prior_triggers
            else None
        )
    payload = result.to_dict()
    if result.is_error and actual != args:
        payload["attempted_args"] = actual
    feedback = json.dumps(payload, ensure_ascii=False)
    return feedback, not result.is_error
