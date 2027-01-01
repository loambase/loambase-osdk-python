from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class KpiDiffItem:
    metric: str
    label: str
    before: float
    after: float
    unit: str = ""
    polarity: str = "HIGHER_IS_BETTER"

    def to_dict(self) -> Dict[str, Any]:
        delta = round(self.after - self.before, 4)
        pct = round((delta / abs(self.before)) * 100.0, 2) if abs(self.before) > 1e-9 else 0.0
        return {
            "key": self.metric,
            "metric": self.metric,
            "label": self.label,
            "before": round(self.before, 4),
            "after": round(self.after, 4),
            "delta": delta,
            "deltaPercent": pct,
            "deltaPct": pct,
            "unit": self.unit,
            "polarity": self.polarity,
        }


@dataclass
class PlanDraft:
    plan_id: str
    label: str
    summary: str
    recommended: bool = False
    kpi_diffs: List[KpiDiffItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "planId": self.plan_id,
            "planName": self.label,
            "label": self.label,
            "summary": self.summary,
            "recommended": self.recommended,
            "kpiDiffs": [k.to_dict() for k in self.kpi_diffs],
        }


class BusinessDiffBuilder:
    """Ergonomic builder for workspace Python Functions returning standard Foundry BusinessDiff payloads."""

    def __init__(self, operator_id: str, domain: str, title: str, summary: str) -> None:
        self._operator_id = operator_id
        self._domain = domain
        self._title = title
        self._summary = summary
        self._recommended_plan_id: Optional[str] = None
        self._plans: List[PlanDraft] = []
        self._staged_actions: List[Dict[str, Any]] = []
        self._warnings: List[str] = []
        self._meta: Dict[str, Any] = {
            "deterministic": True,
            "dataTimestamp": datetime.now(timezone.utc).isoformat(),
            "confidence": 0.95,
        }

    def add_plan(self, plan: PlanDraft) -> BusinessDiffBuilder:
        self._plans.append(plan)
        if plan.recommended or self._recommended_plan_id is None:
            self._recommended_plan_id = plan.plan_id
        return self

    def add_staged_action(
        self,
        plan_id: str,
        object_name: str,
        action_name: str,
        display_label: str,
        primary_key_value: str,
        input_payload: Dict[str, Any],
        purpose: str = "",
        risk_level: str = "MEDIUM",
    ) -> BusinessDiffBuilder:
        self._staged_actions.append(
            {
                "planId": plan_id,
                "objectName": object_name,
                "actionName": action_name,
                "displayLabel": display_label,
                "primaryKeyValue": primary_key_value,
                "primaryKeyValues": [primary_key_value],
                "input": input_payload,
                "purpose": purpose or display_label,
                "riskLevel": risk_level,
            }
        )
        return self

    def with_meta(self, **extra: Any) -> BusinessDiffBuilder:
        self._meta.update(extra)
        return self

    def add_warning(self, warning: str) -> BusinessDiffBuilder:
        self._warnings.append(warning)
        return self

    def build(self) -> Dict[str, Any]:
        return {
            "operatorId": self._operator_id,
            "domain": self._domain,
            "title": self._title,
            "summary": self._summary,
            "recommendedPlanId": self._recommended_plan_id or (self._plans[0].plan_id if self._plans else ""),
            "planComparisons": [p.to_dict() for p in self._plans],
            "affectedObjects": [],
            "conflictItems": [],
            "stagedActions": self._staged_actions,
            "warnings": self._warnings,
            "meta": self._meta,
        }
