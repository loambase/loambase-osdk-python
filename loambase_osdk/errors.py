from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

_RETRYABLE_STATUSES = {408, 429, 502, 503, 504}


def _infer_self_repair(
    status_code: int, message: str, code: Optional[str] = None
) -> tuple[bool, Optional[str], Optional[str]]:
    retryable = status_code in _RETRYABLE_STATUSES
    code_upper = (code or "").upper()
    if status_code == 401 or code_upper == "UNAUTHORIZED":
        return (
            False,
            "Authentication token is missing, invalid, or expired. Refresh PAT/OAuth2 credentials or check LOAMBASE_TOKEN.",
            "osdk init",
        )
    if status_code == 403 or "FORBIDDEN" in code_upper:
        return (
            False,
            "Current principal lacks RBAC/RLS permission for this operation. Verify policies and X-Workspace-Id / X-Tenant-Id.",
            "osdk permission ls",
        )
    if status_code == 409 or "CONFLICT" in code_upper:
        if any(k in message.lower() for k in ("draft", "publish")) or "未发布" in message or "状态不允许" in message:
            return (
                False,
                "Target ontology object is still in DRAFT state and must be published before runtime writes.",
                "osdk schema publish <object>",
            )
        return (
            False,
            "Write conflict or duplicate Idempotency-Key. Re-read latest state or use a fresh idempotency_key.",
            None,
        )
    if status_code == 404 or code_upper == "NOT_FOUND":
        return (
            False,
            "Target object, primary key, action, or function was not found. Check .loambase/ontology-manifest.json.",
            "osdk schema ls --json",
        )
    if status_code in (400, 422):
        return (
            False,
            "Request validation failed. Check field wire names, required inputs, and DECIMAL precision in .loambase/ontology-manifest.json.",
            "osdk verify . --json",
        )
    if retryable:
        return (
            True,
            f"Transient HTTP {status_code} error. Safe reads and writes with an Idempotency-Key can be retried with backoff.",
            None,
        )
    return (False, None, None)


class LoambaseApiError(RuntimeError):
    """Raised when a LoamBase Foundry governed API call fails."""

    def __init__(
        self,
        status_code: int,
        message: str,
        body: Any = None,
        *,
        code: Optional[str] = None,
        trace_id: Optional[str] = None,
        details: Optional[Union[Dict[str, Any], List[Any]]] = None,
        retryable: Optional[bool] = None,
        fix_hint: Optional[str] = None,
        suggested_command: Optional[str] = None,
    ) -> None:
        super().__init__(f"LoamBase API error (HTTP {status_code}): {message}")
        self.status_code = status_code
        self.message = message
        self.body = body
        self.code = code
        self.trace_id = trace_id
        self.details = details
        inferred_retryable, inferred_hint, inferred_cmd = _infer_self_repair(
            status_code, message, code
        )
        self.retryable: bool = inferred_retryable if retryable is None else retryable
        self.fix_hint: Optional[str] = fix_hint if fix_hint is not None else inferred_hint
        self.suggested_command: Optional[str] = (
            suggested_command if suggested_command is not None else inferred_cmd
        )

    def to_agent_diagnostic(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.__class__.__name__,
            "status": self.status_code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.code is not None:
            out["code"] = self.code
        if self.trace_id is not None:
            out["traceId"] = self.trace_id
        if self.fix_hint is not None:
            out["fixHint"] = self.fix_hint
        if self.suggested_command is not None:
            out["suggestedCommand"] = self.suggested_command
        if self.details is not None:
            out["details"] = self.details
        return out


__all__ = ["LoambaseApiError"]
