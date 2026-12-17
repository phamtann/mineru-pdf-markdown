"""Shared verification gate report data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class CheckItem:
    """Result of a single independent verification check."""

    name: str
    passed: bool
    severity: Literal["error", "warning", "info"] = "error"
    message: str = ""
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "message": self.message,
            "details": list(self.details),
        }


@dataclass
class GateReport:
    """Aggregated report returned by ``verify_markdown`` and ``verify_html``."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckItem] = field(default_factory=list)

    @classmethod
    def from_checks(
        cls,
        checks: list[CheckItem],
        stats: dict[str, Any] | None = None,
    ) -> GateReport:
        errors: list[str] = []
        warnings: list[str] = []
        for item in checks:
            if item.passed:
                continue
            summary = f"[{item.name}] {item.message}" if item.message else f"[{item.name}] failed"
            if item.severity == "error":
                errors.append(summary)
            elif item.severity == "warning":
                warnings.append(summary)
        return cls(
            passed=(len(errors) == 0),
            errors=errors,
            warnings=warnings,
            stats=dict(stats or {}),
            checks=list(checks),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "stats": dict(self.stats),
            "checks": [c.to_dict() for c in self.checks],
        }
