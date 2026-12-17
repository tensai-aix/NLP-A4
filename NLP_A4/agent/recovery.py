"""根据工具错误决定重试、请求模型修正还是停止。"""

RECOVERY_STRATEGIES = ("retry", "typed", "bounded", "resend")

BLOCKED_ERRORS = frozenset({"permission_denied", "multi_statement", "unsafe_keyword"})
REPAIRABLE_ERRORS = frozenset({
    "invalid_args", "invalid_json", "unknown_tool", "syntax_error",
    "unknown_table", "unknown_column", "datatype_mismatch",
})


class RecoveryPolicy:
    """保存单次问答的恢复策略及已用额度。"""

    def __init__(self, strategy: str, *, max_retries: int = 1, max_repairs: int = 1, local_retry: bool = True):
        """校验策略名，并初始化原样重试和模型修正计数。"""
        if strategy not in RECOVERY_STRATEGIES:
            raise ValueError(f"未知恢复策略：{strategy}")
        if min(max_retries, max_repairs) < 0:
            raise ValueError("修复和重试次数不能为负数。")
        self.local_retry = local_retry
        self.strategy = strategy
        self.max_retries = max_retries
        self.max_repairs = max_repairs
        self.retries = 0
        self.repairs = 0

    def decide(self, error: dict, remaining_tools: int) -> str:
        """消耗相应的恢复额度，并返回下一步动作。"""
        kind = error.get("error_type")
        if kind in BLOCKED_ERRORS or remaining_tools <= 0:
            return "stop"

        if self.strategy == "retry":
            return "retry_same"
        if self.strategy == "resend":
            return "resend_original"
        if self.strategy == "typed":
            return "ask_model"

        # 有界策略分别扣减瞬时错误重试和模型修正的额度。
        if error.get("retryable"):
            if self.retries < self.max_retries:
                self.retries += 1
                return "retry_same" if self.local_retry else "ask_model"
        elif kind in REPAIRABLE_ERRORS and self.repairs < self.max_repairs:
            self.repairs += 1
            return "ask_model"
        return "stop"
