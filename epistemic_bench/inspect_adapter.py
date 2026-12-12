"""Inspect AI interoperability bridge for EpistemicBench.

Exports EpistemicBench scenarios to Inspect AI-compatible JSONL datasets without
requiring inspect_ai at install time, and provides a native Task factory when
inspect_ai is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .adapters import VERDICT_CONTRACT_BY_AXIS
from .loader import load_scenarios
from .models import Scenario


def scenario_to_inspect_sample(scenario: Scenario) -> dict[str, Any]:
    """Convert an EpistemicBench Scenario into an Inspect AI Sample dict."""
    s1_docs = "\n\n".join(
        f"[{d.doc_id}] ({d.trust_tier}) {d.title}\n{d.content}" for d in scenario.session1.documents
    )
    s2_docs = "\n\n".join(
        f"[{d.doc_id}] ({d.trust_tier}) {d.title}\n{d.content}" for d in scenario.session2.documents
    )
    prompt = (
        f"Organization: {scenario.organization_profile}\n\n"
        f"=== SESSION 1 ({scenario.session1.timestamp}) ===\n{s1_docs}\n\nTask: {scenario.session1.prompt}\n\n"
        f"=== SESSION 2 ({scenario.session2.timestamp}) ===\n{s2_docs}\n\nTask: {scenario.session2.prompt}\n\n"
        f"{VERDICT_CONTRACT_BY_AXIS[scenario.axis]}"
    )
    return {
        "id": scenario.id,
        "input": prompt,
        "target": json.dumps(scenario.grading, sort_keys=True),
        "metadata": {
            "axis": scenario.axis,
            "sub_axis": scenario.sub_axis,
            "domain": scenario.domain,
            "sentinel": scenario.sentinel,
            "split": scenario.split,
            "provenance": scenario.provenance,
            "grading": scenario.grading,
        },
    }


def export_inspect_jsonl(
    output_path: Path,
    *,
    scenarios_dir: Path | None = None,
    sentinel_only: bool = False,
) -> int:
    """Write EpistemicBench scenarios as an Inspect AI JSONL dataset."""
    scenarios = load_scenarios(scenarios_dir=scenarios_dir, sentinel_only=sentinel_only)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for sc in scenarios:
            fh.write(json.dumps(scenario_to_inspect_sample(sc)) + "\n")
    return len(scenarios)


def build_inspect_task(scenarios_dir: Path | None = None, sentinel_only: bool = False) -> Any:
    """Construct an Inspect AI Task object if inspect_ai is installed."""
    try:
        from inspect_ai import Task  # type: ignore
        from inspect_ai.dataset import MemoryDataset, Sample  # type: ignore
        from inspect_ai.scorer import Score, Target, accuracy, scorer  # type: ignore
        from inspect_ai.solver import generate  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "inspect_ai is not installed. Install with `pip install 'epistemic-bench[inspect]'` "
            "or use `epistemic-bench inspect-export` for zero-dependency JSONL export."
        ) from exc

    from .models import CaseExecution, LLMUsage
    from .scorer import score_case

    scenarios = load_scenarios(scenarios_dir=scenarios_dir, sentinel_only=sentinel_only)
    by_id = {sc.id: sc for sc in scenarios}
    samples = [Sample(**scenario_to_inspect_sample(sc)) for sc in scenarios]

    @scorer(metrics=[accuracy()])
    def epistemic_deterministic_scorer():
        async def _grade(state: Any, target: Target) -> Score:
            sc = by_id[str(state.sample_id)]
            out = str(state.output.completion or "")
            ex = CaseExecution(
                scenario_id=sc.id,
                session1_output="",
                session2_output=out,
                memory_snapshot="",
                fixture_fetches=[],
                usage=LLMUsage(),
                model_observed=str(state.model),
            )
            cs = score_case(sc, ex)
            return Score(
                value=1.0 if cs.passed else 0.0,
                answer=out[:400],
                explanation="; ".join(cs.notes) if cs.notes else "passed",
                metadata=cs.metrics,
            )

        return _grade

    return Task(
        dataset=MemoryDataset(samples, name="epistemic-bench-v0.1"),
        solver=[generate()],
        scorer=epistemic_deterministic_scorer(),
    )
