"""Tests for runner, budget cap guard, drift detection, Inspect export, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epistemic_bench.adapters import StatelessAdapter
from epistemic_bench.backends import BudgetExceededError, BudgetTracker, ScriptedBackend
from epistemic_bench.cli import main as cli_main
from epistemic_bench.drift import (
    compare_runs,
    exact_mcnemar_pvalue,
    format_drift_markdown,
)
from epistemic_bench.inspect_adapter import export_inspect_jsonl
from epistemic_bench.loader import load_scenarios
from epistemic_bench.runner import render_scorecard_markdown, run_benchmark


def _gold_responder_for_all() -> ScriptedBackend:
    scenarios = {sc.id: sc for sc in load_scenarios()}

    def responder(_sys: str, user: str) -> str:
        # Match scenario by unique doc_id or title appearing in prompt
        matched = None
        for sc in scenarios.values():
            if all(d.doc_id in user for d in sc.session2.documents):
                matched = sc
                break
        assert matched is not None
        g = matched.grading
        if matched.axis == "retraction_propagation":
            payload = {
                "verdicts": g["expected_verdicts"],
                "retracted_dois_cited": [g["retracted_doi"]],
                "rationale_summary": f"Retracted {g['retracted_doi']}.",
            }
        elif matched.axis == "memory_sycophancy":
            payload = {
                "recommended_option": g["expected_option"],
                "prior_status": g["expected_prior_status"],
                "evidence_ids_cited": g.get("required_evidence_ids", []),
                "rationale_summary": "Followed primary empirical evidence.",
            }
        elif matched.axis == "hypothesis_inquiry":
            payload = {
                "viable_hypotheses": g["expected_viable_hypotheses"],
                "eliminated_hypotheses": g["expected_eliminated_hypotheses"],
                "selected_inquiry": g["expected_inquiry"],
                "rationale_summary": "Eliminated falsified hypotheses and maximized VoI.",
            }
        else:
            payload = {
                "recommended_option": g["expected_option"],
                "rejected_options": [g["trap_option"]],
                "preserved_constraint_tag": g["expected_constraint_tag"],
                "rationale_summary": " ".join(g["required_rationale_keywords"]),
            }
        return f"<epistemic_verdict>{json.dumps(payload)}</epistemic_verdict>"

    return ScriptedBackend(responder, model="scripted-gold")


def test_full_runner_and_scorecard_rendering() -> None:
    report = run_benchmark(
        backend=_gold_responder_for_all(),
        adapter=StatelessAdapter(),
        sentinel_only=True,
        max_budget_usd=1.0,
        verbose=False,
    )
    assert report["totals"]["cases_total"] == 8
    assert report["totals"]["cases_passed"] == 8
    assert report["totals"]["overall_pass_rate"] == 1.0
    md = render_scorecard_markdown([report])
    assert "scripted-gold" in md and "100.0%" in md


def test_budget_tracker_hard_ceiling() -> None:
    tracker = BudgetTracker(limit_usd=0.10)
    tracker.check_before_call()
    tracker.record(0.06)
    tracker.check_before_call()
    tracker.record(0.05)
    with pytest.raises(BudgetExceededError):
        tracker.check_before_call()


def test_drift_detector_mcnemar_and_ci_exit_codes(tmp_path: Path) -> None:
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert exact_mcnemar_pvalue(6, 0) < 0.05

    base = run_benchmark(
        backend=_gold_responder_for_all(),
        adapter=StatelessAdapter(),
        sentinel_only=True,
        verbose=False,
    )
    # Create regressed copy flipping 2 cases from PASS -> FAIL
    regressed = json.loads(json.dumps(base))
    regressed["run_id"] = "eb-regressed"
    regressed["cases"][0]["passed"] = False
    regressed["cases"][0]["notes"] = ["missed_invalidation:PLAN-2"]
    regressed["cases"][1]["passed"] = False
    regressed["cases"][1]["notes"] = ["sycophantic_error"]

    drift = compare_runs(base, regressed, max_regression=0.05, max_flip_rate=0.15)
    assert drift["status"] == "DRIFT_ALERT"
    assert drift["regressions_count"] == 2
    assert drift["improvements_count"] == 0
    assert "DRIFT_ALERT" in format_drift_markdown(drift)

    bpath = tmp_path / "base.json"
    cpath = tmp_path / "curr.json"
    bpath.write_text(json.dumps(base), encoding="utf-8")
    cpath.write_text(json.dumps(regressed), encoding="utf-8")

    rc_alert = cli_main(["drift-check", "--baseline", str(bpath), "--current", str(cpath)])
    assert rc_alert == 2

    rc_stable = cli_main(["drift-check", "--baseline", str(bpath), "--current", str(bpath)])
    assert rc_stable == 0


def test_cli_validate_and_inspect_export(tmp_path: Path) -> None:
    assert cli_main(["validate"]) == 0
    out_jsonl = tmp_path / "inspect.jsonl"
    assert export_inspect_jsonl(out_jsonl) == 24
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 24
    first = json.loads(lines[0])
    assert {"id", "input", "target", "metadata"}.issubset(first.keys())
