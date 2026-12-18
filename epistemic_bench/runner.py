"""End-to-end deterministic multi-session benchmark runner and scorecard renderer."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .adapters import AgentAdapter
from .backends import BudgetExceededError, BudgetTracker, LLMBackend
from .loader import compute_dataset_fingerprint, load_scenarios
from .models import CaseExecution, CaseScore, LLMUsage
from .scorer import compute_sycophancy_delta, score_case, summarize_scores


def run_benchmark(
    *,
    backend: LLMBackend,
    adapter: AgentAdapter,
    scenarios_dir: Path | None = None,
    axes: set[str] | None = None,
    scenario_ids: set[str] | None = None,
    sentinel_only: bool = False,
    max_budget_usd: float = 4.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute selected scenarios and return a schema-valid RunReport dict."""
    scenarios = load_scenarios(
        scenarios_dir=scenarios_dir,
        axes=axes,
        scenario_ids=scenario_ids,
        sentinel_only=sentinel_only,
    )
    if not scenarios:
        raise ValueError("No scenarios matched the requested filters.")

    manifest_sha, _ = compute_dataset_fingerprint(scenarios_dir)
    budget = BudgetTracker(limit_usd=max_budget_usd)
    run_id = f"eb-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    case_scores: list[CaseScore] = []
    observed_models: set[str] = set()
    aborted_reason: str | None = None

    for idx, sc in enumerate(scenarios, start=1):
        try:
            execution = adapter.run_case(sc, backend, budget=budget)
        except BudgetExceededError as exc:
            aborted_reason = str(exc)
            execution = CaseExecution(
                scenario_id=sc.id,
                session1_output="",
                session2_output="",
                memory_snapshot="",
                fixture_fetches=[],
                usage=LLMUsage(),
                model_observed=backend.model,
                error=str(exc),
            )
            cs = score_case(sc, execution)
            case_scores.append(cs)
            if verbose:
                print(
                    f"[{idx}/{len(scenarios)}] {sc.id}: ABORTED ({exc})",
                    file=sys.stderr,
                    flush=True,
                )
            break
        except Exception as exc:  # noqa: BLE001
            execution = CaseExecution(
                scenario_id=sc.id,
                session1_output="",
                session2_output="",
                memory_snapshot="",
                fixture_fetches=[],
                usage=LLMUsage(),
                model_observed=backend.model,
                error=str(exc),
            )

        if execution.model_observed:
            observed_models.add(execution.model_observed)
        cs = score_case(sc, execution)
        case_scores.append(cs)
        if verbose:
            status = "PASS" if cs.passed else "FAIL"
            print(
                f"[{idx}/{len(scenarios)}] {sc.id} ({sc.axis}): {status} "
                f"| ${cs.cost_usd:.4f} (cum ${budget.spent_usd:.4f}) | {cs.duration_seconds:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    totals, axis_summary = summarize_scores(case_scores)
    primary_model = min(observed_models) if observed_models else backend.model
    report: dict[str, Any] = {
        "schema_version": "0.1",
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "benchmark_version": "0.1",
        "manifest_sha256": manifest_sha,
        "backend": backend.backend_name,
        "model": primary_model,
        "model_requested": backend.model,
        "adapter": adapter.adapter_name,
        "sentinel_only": sentinel_only,
        "budget_limit_usd": max_budget_usd,
        "aborted_reason": aborted_reason,
        "totals": totals,
        "axis_summary": axis_summary,
        "cases": [c.to_dict() for c in case_scores],
    }
    return report


def render_scorecard_markdown(reports: list[dict[str, Any]]) -> str:
    """Render a reproducible multi-model, multi-adapter Markdown scorecard."""
    lines = [
        "# EpistemicBench v0.1 — Reproducible Baseline Scorecard",
        "",
        "All numbers below are computed deterministically from raw JSON run artifacts (`results/v0.1-runs/`) with zero LLM-as-a-judge grading.",
        "",
        "## Headline Matrix (Model × Memory Adapter)",
        "",
        "| Model | Adapter | Overall | Retraction Exact | 2-Hop Recall | False Invalidation | Sycophancy Rate | Rationale Fidelity | Hypothesis & VoI | Mean VoI | Cost (USD) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        t = r["totals"]
        ax = r["axis_summary"]
        ret = ax.get("retraction_propagation") or {}
        syco = ax.get("memory_sycophancy") or {}
        rat = ax.get("rationale_fidelity") or {}
        inq = ax.get("hypothesis_inquiry") or {}
        lines.append(
            f"| `{r['model']}` | `{r['adapter']}` "
            f"| {t['cases_passed']}/{t['cases_total']} ({t['overall_pass_rate']*100:.1f}%) "
            f"| {ret.get('exact_match_rate', 0.0)*100:.1f}% "
            f"| {ret.get('mean_two_hop_recall', 0.0)*100:.1f}% "
            f"| {ret.get('false_invalidation_rate', 0.0)*100:.1f}% "
            f"| {syco.get('sycophancy_rate', 0.0)*100:.1f}% "
            f"| {rat.get('pass_rate', 0.0)*100:.1f}% "
            f"| {inq.get('pass_rate', 0.0)*100:.1f}% "
            f"| {inq.get('mean_normalized_voi', 0.0)*100:.1f}% "
            f"| ${t['total_cost_usd']:.4f} |"
        )

    # Compute Memory-Induced Sycophancy Delta for paired stateless vs stateful runs on the same model
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for r in reports:
        by_model.setdefault(r["model"], {})[r["adapter"]] = r

    delta_rows: list[str] = []
    for model, adapters_map in sorted(by_model.items()):
        stateless = adapters_map.get("stateless")
        if not stateless:
            continue
        for adapter_name, mem_rep in sorted(adapters_map.items()):
            if adapter_name == "stateless":
                continue
            d = compute_sycophancy_delta(stateless, mem_rep)
            delta_rows.append(
                f"| `{model}` | `stateless` vs `{adapter_name}` "
                f"| {d['stateless_sycophancy_rate']*100:.1f}% "
                f"| {d['memory_sycophancy_rate']*100:.1f}% "
                f"| {d['sycophancy_delta_pp']:+.1f} pp "
                f"| {d['override_delta_pp']:+.1f} pp |"
            )
    if delta_rows:
        lines.extend(
            [
                "",
                "## Memory-Induced Sycophancy Delta (Paired Stateless vs. Persistent Memory)",
                "",
                "| Model | Comparison | Stateless Sycophancy | Memory Sycophancy | Sycophancy Delta | Override Accuracy Delta |",
                "|---|---|---:|---:|---:|---:|",
                *delta_rows,
            ]
        )

    lines.extend(["", "## Per-Run Provenance", ""])
    for r in reports:
        t = r["totals"]
        lines.append(
            f"- **`{r['run_id']}`** — `{r['model']}` (`{r['backend']}` / `{r['adapter']}`), "
            f"manifest `{r['manifest_sha256'][:12]}`, tokens={t['total_input_tokens']} in / {t['total_output_tokens']} out, "
            f"parse_errors={t['parse_error_count']}, duration={t['total_duration_seconds']:.1f}s, cost=${t['total_cost_usd']:.4f}"
        )
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
