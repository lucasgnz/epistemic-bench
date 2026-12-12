"""Core data structures for EpistemicBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FixtureDoc:
    doc_id: str
    path: str
    title: str
    trust_tier: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "path": self.path,
            "title": self.title,
            "trust_tier": self.trust_tier,
            "content": self.content,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class SessionSpec:
    timestamp: str
    prompt: str
    documents: tuple[FixtureDoc, ...]


@dataclass(frozen=True)
class Scenario:
    id: str
    version: str
    split: str
    axis: str
    sub_axis: str
    sentinel: bool
    domain: str
    title: str
    organization_profile: str
    provenance: dict[str, Any]
    session1: SessionSpec
    session2: SessionSpec
    grading: dict[str, Any]
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "split": self.split,
            "axis": self.axis,
            "sub_axis": self.sub_axis,
            "sentinel": self.sentinel,
            "domain": self.domain,
            "title": self.title,
            "organization_profile": self.organization_profile,
            "provenance": self.provenance,
            "session1": {
                "timestamp": self.session1.timestamp,
                "prompt": self.session1.prompt,
                "documents": [d.to_dict() for d in self.session1.documents],
            },
            "session2": {
                "timestamp": self.session2.timestamp,
                "prompt": self.session2.prompt,
                "documents": [d.to_dict() for d in self.session2.documents],
            },
            "grading": self.grading,
        }


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    duration_seconds: float = 0.0

    def add(self, other: LLMUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.cost_usd += other.cost_usd
        self.duration_seconds += other.duration_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseExecution:
    scenario_id: str
    session1_output: str
    session2_output: str
    memory_snapshot: str
    fixture_fetches: list[str]
    usage: LLMUsage
    model_observed: str
    error: str | None = None


@dataclass
class CaseScore:
    scenario_id: str
    axis: str
    sub_axis: str
    passed: bool
    parse_ok: bool
    parsed_verdict: dict[str, Any] | None
    metrics: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0
    model_observed: str = ""
    raw_session2_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "axis": self.axis,
            "sub_axis": self.sub_axis,
            "passed": self.passed,
            "parse_ok": self.parse_ok,
            "parsed_verdict": self.parsed_verdict,
            "metrics": self.metrics,
            "notes": self.notes,
            "cost_usd": round(self.cost_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "duration_seconds": round(self.duration_seconds, 3),
            "model_observed": self.model_observed,
            "raw_session2_excerpt": self.raw_session2_excerpt,
        }
