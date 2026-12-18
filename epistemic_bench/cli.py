"""Command-line interface for EpistemicBench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import build_adapter
from .backends import build_backend
from .drift import compare_runs, format_drift_markdown
from .fixtures_server import FrozenFixtureServer
from .inspect_adapter import export_inspect_jsonl
from .loader import (
    compute_dataset_fingerprint,
    default_manifest_path,
    default_scenarios_dir,
    load_scenarios,
    verify_manifest,
)
from .runner import render_scorecard_markdown, run_benchmark, save_report


def cmd_list(args: argparse.Namespace) -> int:
    axes = set(args.axis) if args.axis else None
    scenarios = load_scenarios(
        scenarios_dir=Path(args.scenarios_dir) if args.scenarios_dir else None,
        axes=axes,
        sentinel_only=args.sentinel,
    )
    for sc in scenarios:
        flag = "[sentinel]" if sc.sentinel else "          "
        print(f"{sc.id:<36} {sc.axis:<24} {sc.sub_axis:<24} {flag} {sc.title}")
    print(f"\nTotal: {len(scenarios)} scenarios")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    sdir = Path(args.scenarios_dir) if args.scenarios_dir else default_scenarios_dir()
    scenarios = load_scenarios(scenarios_dir=sdir)
    agg, per_file = compute_dataset_fingerprint(sdir)
    ok, errors = verify_manifest(
        manifest_path=Path(args.manifest) if args.manifest else default_manifest_path(),
        scenarios_dir=sdir,
    )
    print(f"Validated {len(scenarios)} scenarios in {sdir}")
    print(f"Aggregate SHA-256: {agg} ({len(per_file)} files)")
    if ok:
        print("Manifest integrity: OK")
        return 0
    print("Manifest integrity: FAILED", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def cmd_run(args: argparse.Namespace) -> int:
    backend = build_backend(
        args.backend,
        args.model,
        base_url=args.base_url,
        effort=args.effort,
    )
    adapter = build_adapter(
        args.adapter,
        mcp_cmd=args.mcp_cmd,
        max_memory_chars=args.max_memory_chars,
    )
    axes = set(args.axis) if args.axis else None
    ids = set(args.case) if args.case else None
    report = run_benchmark(
        backend=backend,
        adapter=adapter,
        scenarios_dir=Path(args.scenarios_dir) if args.scenarios_dir else None,
        axes=axes,
        scenario_ids=ids,
        sentinel_only=args.sentinel,
        max_budget_usd=args.max_budget_usd,
        verbose=not args.quiet,
    )
    if args.output:
        save_report(report, Path(args.output))
        if not args.quiet:
            print(f"Saved report -> {args.output}", file=sys.stderr)
    else:
        print(json.dumps(report, indent=2))
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    drift = compare_runs(
        baseline,
        current,
        max_regression=args.max_regression,
        max_flip_rate=args.max_flip_rate,
    )
    if args.json_output:
        Path(args.json_output).write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
    md = format_drift_markdown(drift)
    if args.markdown_output:
        Path(args.markdown_output).write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.fail_on_drift and drift["status"] != "STABLE":
        return 2
    return 0


def cmd_scorecard(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    md = render_scorecard_markdown(reports)
    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


def cmd_inspect_export(args: argparse.Namespace) -> int:
    count = export_inspect_jsonl(
        Path(args.output),
        scenarios_dir=Path(args.scenarios_dir) if args.scenarios_dir else None,
        sentinel_only=args.sentinel,
    )
    print(f"Exported {count} Inspect AI JSONL samples -> {args.output}")
    return 0


def cmd_serve_fixtures(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(scenario_ids={args.case})
    if not scenarios:
        print(f"Scenario not found: {args.case}", file=sys.stderr)
        return 1
    srv = FrozenFixtureServer(scenarios[0], host="127.0.0.1", port=args.port)
    url = srv.start()
    print(f"Serving frozen fixtures for `{args.case}` at {url} (Ctrl-C to stop)")
    try:
        import time

        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="epistemic-bench",
        description="Open, vendor-neutral, deterministic benchmark for knowledge compounding, belief revision, and inquiry prioritization in AI agents.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available benchmark scenarios.")
    p_list.add_argument("--scenarios-dir", default=None)
    p_list.add_argument("--axis", action="append", default=None)
    p_list.add_argument("--sentinel", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_val = sub.add_parser("validate", help="Validate scenarios and SHA-256 rotation manifest.")
    p_val.add_argument("--scenarios-dir", default=None)
    p_val.add_argument("--manifest", default=None)
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Run benchmark against a backend and memory adapter.")
    p_run.add_argument("--backend", required=True, choices=["openai", "anthropic", "gemini", "claude-cli", "codex-cli"])
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--adapter", default="flat-memory", choices=["stateless", "flat-memory", "mcp"])
    p_run.add_argument("--mcp-cmd", default=None, help="Custom stdio MCP server command (for --adapter mcp).")
    p_run.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    p_run.add_argument("--effort", default=None, help="Reasoning effort level for supported backends.")
    p_run.add_argument("--axis", action="append", default=None)
    p_run.add_argument("--case", action="append", default=None)
    p_run.add_argument("--sentinel", action="store_true", help="Run only the 8-case daily drift sentinel subset.")
    p_run.add_argument("--max-budget-usd", type=float, default=4.0)
    p_run.add_argument("--max-memory-chars", type=int, default=1200)
    p_run.add_argument("--scenarios-dir", default=None)
    p_run.add_argument("--output", "-o", default=None)
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_diff = sub.add_parser("diff", help="Compare two run reports to detect silent API or memory drift.")
    p_diff.add_argument("baseline")
    p_diff.add_argument("current")
    p_diff.add_argument("--max-regression", type=float, default=0.05)
    p_diff.add_argument("--max-flip-rate", type=float, default=0.15)
    p_diff.add_argument("--json-output", default=None)
    p_diff.add_argument("--markdown-output", default=None)
    p_diff.add_argument("--fail-on-drift", action="store_true")
    p_diff.set_defaults(func=cmd_diff)

    p_dc = sub.add_parser("drift-check", help="CI gate alias for `diff --fail-on-drift`.")
    p_dc.add_argument("--baseline", required=True)
    p_dc.add_argument("--current", required=True)
    p_dc.add_argument("--max-regression", type=float, default=0.05)
    p_dc.add_argument("--max-flip-rate", type=float, default=0.15)
    p_dc.add_argument("--json-output", default=None)
    p_dc.add_argument("--markdown-output", default=None)
    p_dc.set_defaults(func=cmd_diff, fail_on_drift=True)

    p_sc = sub.add_parser("scorecard", help="Render Markdown scorecard from one or more JSON run reports.")
    p_sc.add_argument("reports", nargs="+")
    p_sc.add_argument("--output", "-o", default=None)
    p_sc.set_defaults(func=cmd_scorecard)

    p_ins = sub.add_parser("inspect-export", help="Export scenarios to Inspect AI JSONL format.")
    p_ins.add_argument("--output", "-o", required=True)
    p_ins.add_argument("--scenarios-dir", default=None)
    p_ins.add_argument("--sentinel", action="store_true")
    p_ins.set_defaults(func=cmd_inspect_export)

    p_srv = sub.add_parser("serve-fixtures", help="Serve one scenario's frozen HTTP fixtures locally.")
    p_srv.add_argument("--case", required=True)
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=cmd_serve_fixtures)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
