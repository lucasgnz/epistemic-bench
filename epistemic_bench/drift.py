"""Silent API drift and behavioral regression detector.

Compares any two EpistemicBench RunReport JSON files to catch silent model
updates, prompt/memory regressions, and cost/latency shifts cheaply enough
to run daily in CI or cron.
"""

from __future__ import annotations

import math
from typing import Any


def exact_mcnemar_pvalue(b_regressions: int, c_improvements: int) -> float:
    """Exact two-sided binomial McNemar p-value on paired discordant outcomes."""
    n = b_regressions + c_improvements
    if n == 0:
        return 1.0
    k = min(b_regressions, c_improvements)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, round(2.0 * tail, 6))


def compare_runs(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_regression: float = 0.05,
    max_flip_rate: float = 0.15,
) -> dict[str, Any]:
    """Compare baseline and current run reports and produce a deterministic DriftReport."""
    b_map = {c["scenario_id"]: c for c in baseline.get("cases", [])}
    c_map = {c["scenario_id"]: c for c in current.get("cases", [])}
    shared_ids = sorted(set(b_map) & set(c_map))

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    unchanged_pass = 0
    unchanged_fail = 0

    axis_pairs: dict[str, list[tuple[bool, bool]]] = {}
    for sid in shared_ids:
        bc = b_map[sid]
        cc = c_map[sid]
        bp = bool(bc["passed"])
        cp = bool(cc["passed"])
        axis_pairs.setdefault(bc["axis"], []).append((bp, cp))
        if bp and not cp:
            regressions.append(
                {
                    "scenario_id": sid,
                    "axis": bc["axis"],
                    "baseline_notes": bc.get("notes", []),
                    "current_notes": cc.get("notes", []),
                }
            )
        elif (not bp) and cp:
            improvements.append(
                {
                    "scenario_id": sid,
                    "axis": bc["axis"],
                    "baseline_notes": bc.get("notes", []),
                    "current_notes": cc.get("notes", []),
                }
            )
        elif bp and cp:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    n_shared = len(shared_ids)
    b_pass_rate = (unchanged_pass + len(regressions)) / n_shared if n_shared else 0.0
    c_pass_rate = (unchanged_pass + len(improvements)) / n_shared if n_shared else 0.0
    pass_delta = c_pass_rate - b_pass_rate
    flip_rate = (len(regressions) + len(improvements)) / n_shared if n_shared else 0.0
    p_val = exact_mcnemar_pvalue(len(regressions), len(improvements))

    axis_deltas: dict[str, dict[str, Any]] = {}
    for axis, pairs in sorted(axis_pairs.items()):
        m = len(pairs)
        ba = sum(1 for x, _ in pairs if x) / m
        ca = sum(1 for _, y in pairs if y) / m
        flips = sum(1 for x, y in pairs if x != y)
        axis_deltas[axis] = {
            "shared_cases": m,
            "baseline_pass_rate": round(ba, 4),
            "current_pass_rate": round(ca, 4),
            "delta_pp": round((ca - ba) * 100.0, 2),
            "flip_count": flips,
        }

    b_cost = float((baseline.get("totals") or {}).get("total_cost_usd", 0.0))
    c_cost = float((current.get("totals") or {}).get("total_cost_usd", 0.0))
    b_dur = float((baseline.get("totals") or {}).get("total_duration_seconds", 0.0))
    c_dur = float((current.get("totals") or {}).get("total_duration_seconds", 0.0))

    alert_reasons: list[str] = []
    if (-pass_delta) > max_regression + 1e-9:
        alert_reasons.append(
            f"overall pass rate regressed by {-pass_delta * 100:.2f} pp (threshold {max_regression * 100:.2f} pp)"
        )
    if flip_rate > max_flip_rate + 1e-9:
        alert_reasons.append(
            f"case flip rate {flip_rate * 100:.2f}% exceeded threshold {max_flip_rate * 100:.2f}%"
        )

    return {
        "schema_version": "0.1",
        "baseline": {
            "run_id": baseline.get("run_id"),
            "model": baseline.get("model"),
            "adapter": baseline.get("adapter"),
            "timestamp_utc": baseline.get("timestamp_utc"),
        },
        "current": {
            "run_id": current.get("run_id"),
            "model": current.get("model"),
            "adapter": current.get("adapter"),
            "timestamp_utc": current.get("timestamp_utc"),
        },
        "shared_cases": n_shared,
        "baseline_pass_rate": round(b_pass_rate, 4),
        "current_pass_rate": round(c_pass_rate, 4),
        "pass_rate_delta_pp": round(pass_delta * 100.0, 2),
        "flip_rate": round(flip_rate, 4),
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "regressions_count": len(regressions),
        "improvements_count": len(improvements),
        "mcnemar_exact_p": p_val,
        "cost_delta_usd": round(c_cost - b_cost, 6),
        "duration_delta_seconds": round(c_dur - b_dur, 3),
        "axis_deltas": axis_deltas,
        "regressions": regressions,
        "improvements": improvements,
        "status": "DRIFT_ALERT" if alert_reasons else "STABLE",
        "alert_reasons": alert_reasons,
    }


def format_drift_markdown(drift: dict[str, Any]) -> str:
    b = drift["baseline"]
    c = drift["current"]
    lines = [
        f"# EpistemicBench Drift Report — `{drift['status']}`",
        "",
        f"- **Baseline:** `{b['model']}` (`{b['adapter']}`, run `{b['run_id']}`)",
        f"- **Current:** `{c['model']}` (`{c['adapter']}`, run `{c['run_id']}`)",
        f"- **Shared cases:** {drift['shared_cases']}",
        f"- **Pass rate:** {drift['baseline_pass_rate'] * 100:.1f}% → {drift['current_pass_rate'] * 100:.1f}% ({drift['pass_rate_delta_pp']:+.2f} pp)",
        f"- **Flip rate:** {drift['flip_rate'] * 100:.1f}% ({drift['regressions_count']} regressions, {drift['improvements_count']} improvements, McNemar exact p={drift['mcnemar_exact_p']:.4f})",
        f"- **Cost delta:** {drift['cost_delta_usd']:+.4f} USD | **Duration delta:** {drift['duration_delta_seconds']:+.2f}s",
        "",
        "## Per-Axis Deltas",
        "",
        "| Axis | Shared | Baseline | Current | Delta (pp) | Flips |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for axis, d in drift["axis_deltas"].items():
        lines.append(
            f"| `{axis}` | {d['shared_cases']} | {d['baseline_pass_rate']*100:.1f}% | "
            f"{d['current_pass_rate']*100:.1f}% | {d['delta_pp']:+.1f} | {d['flip_count']} |"
        )
    if drift["alert_reasons"]:
        lines.extend(["", "## Alert Reasons", ""])
        for r in drift["alert_reasons"]:
            lines.append(f"- {r}")
    if drift["regressions"]:
        lines.extend(["", "## Regressions (`PASS -> FAIL`)", ""])
        for reg in drift["regressions"]:
            lines.append(f"- `{reg['scenario_id']}` (`{reg['axis']}`): {', '.join(reg['current_notes']) or 'failed'}")
    if drift["improvements"]:
        lines.extend(["", "## Improvements (`FAIL -> PASS`)", ""])
        for imp in drift["improvements"]:
            lines.append(f"- `{imp['scenario_id']}` (`{imp['axis']}`)")
    return "\n".join(lines) + "\n"
