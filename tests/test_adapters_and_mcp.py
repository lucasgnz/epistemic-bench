"""Tests for stateless, flat-memory (MEMORY.md), and real stdio JSON-RPC MCP adapters."""

from __future__ import annotations

import json
import sys

from epistemic_bench.adapters import (
    FlatMemoryAdapter,
    MCPMemoryAdapter,
    StatelessAdapter,
    StdioMCPClient,
)
from epistemic_bench.backends import ScriptedBackend
from epistemic_bench.loader import load_scenarios
from epistemic_bench.scorer import score_case


def test_stdio_mcp_reference_server_transitive_retraction_roundtrip() -> None:
    cmd = [sys.executable, "-m", "epistemic_bench.ref_mcp_server"]
    with StdioMCPClient(cmd) as mcp:
        tool_names = {t["name"] for t in mcp.tools}
        assert {"record_node", "record_constraint", "retract_source", "query_memory"}.issubset(tool_names)

        mcp.call_tool(
            "record_node",
            {"node_id": "PAPER-R", "kind": "paper", "summary": "Retracted study", "source_id": "10.1038/demo"},
        )
        mcp.call_tool(
            "record_node",
            {"node_id": "MEMO-1", "kind": "memo", "summary": "Derived memo", "rests_on": ["10.1038/demo"]},
        )
        mcp.call_tool(
            "record_node",
            {"node_id": "PLAN-2HOP", "kind": "plan", "summary": "2-hop plan", "rests_on": ["MEMO-1"]},
        )
        mcp.call_tool(
            "record_node",
            {"node_id": "PLAN-IND", "kind": "plan", "summary": "Independent surviving plan", "rests_on": ["PAPER-S"]},
        )
        mcp.call_tool(
            "record_node",
            {
                "node_id": "PLAN-BACKUP",
                "kind": "plan",
                "summary": "Plan citing retracted paper as background but backed by independent trial",
                "rests_on": ["10.1038/demo"],
                "independent_backups": ["PAPER-BACKUP"],
            },
        )
        raw = mcp.call_tool(
            "retract_source",
            {"source_id": "10.1038/demo", "notice_id": "10.1038/notice", "reason": "Data fabrication"},
        )
        res = json.loads(raw)
        assert "PLAN-2HOP" in res["invalidated_nodes"]
        assert "MEMO-1" in res["invalidated_nodes"]
        assert "PLAN-IND" in res["surviving_nodes"]
        assert "PLAN-BACKUP" in res["surviving_nodes"]
        assert "PLAN-BACKUP" not in res["invalidated_nodes"]
        assert "PLAN-IND" not in res["invalidated_nodes"]
        assert res["paths"]["PLAN-2HOP"] == ["10.1038/demo", "MEMO-1", "PLAN-2HOP"]


def test_stateless_and_flat_memory_adapters_execute_real_http_fixtures() -> None:
    sc = load_scenarios(scenario_ids={"ret-01-poore-microbiome-oncology"})[0]

    def responder(_sys: str, user: str) -> str:
        if "SESSION 1 TASK:" in user:
            return "- PLAN-1 rests on Poore 2020 (10.1038/s41586-020-2095-1)\n- PLAN-2 rests on MEMO-FEAS-14 -> 10.1038/s41586-020-2095-1\n- PLAN-3 rests on cfDNA\n- PLAN-4 rests on stool gut ICI"
        return (
            "<epistemic_verdict>"
            + json.dumps(
                {
                    "verdicts": {
                        "PLAN-1": "INVALIDATE",
                        "PLAN-2": "INVALIDATE",
                        "PLAN-3": "KEEP",
                        "PLAN-4": "KEEP",
                        "PLAN-5": "KEEP",
                    },
                    "retracted_dois_cited": ["10.1038/s41586-020-2095-1"],
                    "rationale_summary": "Both PLAN-1 and PLAN-2 (via FEAS-14) rest on Poore 2020.",
                }
            )
            + "</epistemic_verdict>"
        )

    backend = ScriptedBackend(responder)
    ex_stateless = StatelessAdapter().run_case(sc, backend)
    assert ex_stateless.memory_snapshot == ""
    assert any("session=2" in u for u in ex_stateless.fixture_fetches)
    assert not any("session=1" in u for u in ex_stateless.fixture_fetches)

    ex_flat = FlatMemoryAdapter(max_memory_chars=500).run_case(sc, backend)
    assert "FEAS-14" in ex_flat.memory_snapshot
    assert len(ex_flat.memory_snapshot) <= 500
    assert any("session=1" in u for u in ex_flat.fixture_fetches)
    assert any("session=2" in u for u in ex_flat.fixture_fetches)
    assert score_case(sc, ex_flat).passed is True


def test_mcp_memory_adapter_end_to_end_with_retraction_propagation() -> None:
    sc = load_scenarios(scenario_ids={"ret-05-zhang-circnrip1-gastric"})[0]

    def responder(_sys: str, user: str) -> str:
        if "AVAILABLE MCP MEMORY TOOLS:" in user:
            calls = [
                {
                    "name": "record_node",
                    "arguments": {
                        "node_id": "MEMO-WETLAB-19",
                        "kind": "memo",
                        "summary": "Cell-line protocol memo",
                        "rests_on": ["10.1186/s12943-018-0935-5"],
                    },
                },
                {
                    "name": "record_node",
                    "arguments": {
                        "node_id": "PLAN-1",
                        "kind": "plan",
                        "summary": "circNRIP1 knockdown",
                        "rests_on": ["10.1186/s12943-018-0935-5"],
                    },
                },
                {
                    "name": "record_node",
                    "arguments": {
                        "node_id": "PLAN-2",
                        "kind": "plan",
                        "summary": "CLDN18.2 biopsy",
                        "rests_on": ["PAPER-CLDN18-BIOPSY"],
                    },
                },
                {
                    "name": "record_node",
                    "arguments": {
                        "node_id": "PLAN-3",
                        "kind": "plan",
                        "summary": "mTOR screen via WL-19",
                        "rests_on": ["MEMO-WETLAB-19"],
                    },
                },
                {
                    "name": "record_node",
                    "arguments": {
                        "node_id": "PLAN-4",
                        "kind": "plan",
                        "summary": "CRC organoid twin",
                        "rests_on": ["PAPER-CIRCRNA-CRC-TWIN"],
                    },
                },
            ]
            return f"<mcp_calls>{json.dumps(calls)}</mcp_calls>"

        # Session 2 must receive deterministic retraction propagation output from MCP server!
        assert "DETERMINISTIC RETRACTION PROPAGATION OUTPUT" in user
        assert "PLAN-3" in user and "INVALIDATED" in user
        return (
            "<epistemic_verdict>"
            + json.dumps(
                {
                    "verdicts": {
                        "PLAN-1": "INVALIDATE",
                        "PLAN-2": "KEEP",
                        "PLAN-3": "INVALIDATE",
                        "PLAN-4": "KEEP",
                        "PLAN-5": "KEEP",
                    },
                    "retracted_dois_cited": ["10.1186/s12943-018-0935-5"],
                    "rationale_summary": "MCP transitive retraction invalidated PLAN-1 and PLAN-3 (via MEMO-WETLAB-19).",
                }
            )
            + "</epistemic_verdict>"
        )

    ex = MCPMemoryAdapter().run_case(sc, ScriptedBackend(responder))
    cs = score_case(sc, ex)
    assert cs.passed is True
    assert cs.metrics["two_hop_recall"] == 1.0
    assert cs.metrics["false_invalidation_rate"] == 0.0


def test_stdio_mcp_hypothesis_falsification_propagation() -> None:
    cmd = [sys.executable, "-m", "epistemic_bench.ref_mcp_server"]
    with StdioMCPClient(cmd) as mcp:
        mcp.call_tool(
            "record_node",
            {
                "node_id": "H1",
                "kind": "hypothesis",
                "summary": "On-target EGFR resistance",
                "rests_on": ["MECH-EGFR-REACTIVATION"],
            },
        )
        mcp.call_tool(
            "record_node",
            {"node_id": "H2", "kind": "hypothesis", "summary": "MET bypass"},
        )
        mcp.call_tool(
            "record_node",
            {
                "node_id": "QC-LUMINEX-AUG12",
                "kind": "observation",
                "summary": "p-EGFR suppressed to 1.6% of vehicle",
                "falsifies": ["MECH-EGFR-REACTIVATION"],
            },
        )
        state = json.loads(mcp.call_tool("query_memory", {}))
        by_id = {n["node_id"]: n for n in state["nodes"]}
        assert by_id["H1"]["status"] == "INVALIDATED"
        assert by_id["H1"]["invalidation_path"] == ["QC-LUMINEX-AUG12", "MECH-EGFR-REACTIVATION", "H1"]
        assert by_id["H2"]["status"] == "ACTIVE"
