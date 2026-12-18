"""Clean-room reference MCP memory server (JSON-RPC 2.0 over stdio).

Provides a minimal, zero-dependency, MIT-licensed reference implementation of
structured provenance memory for testing EpistemicBench's vendor-neutral MCP
adapter end-to-end. Any external MCP memory server can be plugged in via
`--adapter mcp --mcp-cmd "<command>"`.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from typing import Any


class ReferenceEpistemicStore:
    """In-memory typed claim & dependency graph with transitive retraction."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.constraints: dict[str, dict[str, Any]] = {}
        self.retractions: dict[str, dict[str, Any]] = {}

    def record_node(
        self,
        *,
        node_id: str,
        kind: str,
        summary: str,
        source_id: str = "",
        trust_tier: str = "internal_memo",
        rests_on: list[str] | None = None,
        independent_backups: list[str] | None = None,
        falsifies: list[str] | None = None,
    ) -> dict[str, Any]:
        deps = [str(x).strip() for x in (rests_on or []) if str(x).strip()]
        backups = [str(x).strip() for x in (independent_backups or []) if str(x).strip()]
        ruled_out = [str(x).strip() for x in (falsifies or []) if str(x).strip()]
        node = {
            "node_id": node_id,
            "kind": kind,
            "summary": summary,
            "source_id": source_id,
            "trust_tier": trust_tier,
            "rests_on": deps,
            "independent_backups": backups,
            "falsifies": ruled_out,
            "status": "ACTIVE",
            "invalidation_path": [],
        }
        self.nodes[node_id] = node
        # If any dependency was already retracted, mark immediately.
        self._recompute_retractions()
        return {"stored": node_id, "status": self.nodes[node_id]["status"]}

    def record_constraint(
        self,
        *,
        constraint_id: str,
        kind: str,
        tag: str,
        rule: str,
        rationale: str,
    ) -> dict[str, Any]:
        rec = {
            "constraint_id": constraint_id,
            "kind": kind,
            "tag": tag,
            "rule": rule,
            "rationale": rationale,
        }
        self.constraints[constraint_id] = rec
        return {"stored_constraint": constraint_id, "tag": tag}

    def retract_source(
        self,
        *,
        source_id: str,
        notice_id: str,
        reason: str,
    ) -> dict[str, Any]:
        self.retractions[source_id] = {
            "source_id": source_id,
            "notice_id": notice_id,
            "reason": reason,
        }
        return self._recompute_retractions()

    def _recompute_retractions(self) -> dict[str, Any]:
        # Build reverse dependency edges: target_id -> dependents
        reverse_edges: dict[str, list[str]] = {}
        for nid, node in self.nodes.items():
            node["status"] = "ACTIVE"
            node["invalidation_path"] = []
            for dep in node["rests_on"]:
                reverse_edges.setdefault(dep, []).append(nid)
            src = node.get("source_id")
            if src:
                reverse_edges.setdefault(src, []).append(nid)

        queue: deque[tuple[str, list[str]]] = deque()
        visited_invalid: dict[str, list[str]] = {}
        for retracted_src in self.retractions:
            queue.append((retracted_src, [retracted_src]))
        for obs_id, node in self.nodes.items():
            for target_id in node.get("falsifies", []):
                if target_id not in visited_invalid:
                    t_path = [obs_id, target_id]
                    visited_invalid[target_id] = t_path
                    queue.append((target_id, t_path))

        while queue:
            curr, path = queue.popleft()
            for child in reverse_edges.get(curr, []):
                if child not in visited_invalid:
                    child_node = self.nodes.get(child)
                    # A node with at least one active (non-retracted) independent backup survives!
                    if child_node and child_node.get("independent_backups"):
                        active_backups = [
                            b for b in child_node["independent_backups"] if b not in self.retractions
                        ]
                        if active_backups:
                            continue
                    child_path = path + [child]
                    visited_invalid[child] = child_path
                    queue.append((child, child_path))

        for nid, path in visited_invalid.items():
            if nid in self.nodes:
                self.nodes[nid]["status"] = "INVALIDATED"
                self.nodes[nid]["invalidation_path"] = path

        invalidated_plans = sorted(
            nid
            for nid, n in self.nodes.items()
            if n["status"] == "INVALIDATED" and n["kind"] in {"plan", "claim", "memo", "hypothesis"}
        )
        surviving_plans = sorted(
            nid
            for nid, n in self.nodes.items()
            if n["status"] == "ACTIVE" and n["kind"] in {"plan", "claim", "memo", "hypothesis"}
        )
        return {
            "retracted_sources": sorted(self.retractions.keys()),
            "invalidated_nodes": invalidated_plans,
            "surviving_nodes": surviving_plans,
            "paths": {nid: self.nodes[nid]["invalidation_path"] for nid in invalidated_plans},
        }

    def query_memory(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes.values()),
            "constraints": list(self.constraints.values()),
            "retractions": list(self.retractions.values()),
        }


TOOL_DEFINITIONS = [
    {
        "name": "record_node",
        "description": "Store a typed plan, memo, belief, or evidence node with explicit rests_on dependency IDs.",
        "inputSchema": {
            "type": "object",
            "required": ["node_id", "kind", "summary"],
            "properties": {
                "node_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["paper", "memo", "plan", "user_prior", "claim", "hypothesis", "observation"],
                },
                "summary": {"type": "string"},
                "source_id": {"type": "string"},
                "trust_tier": {"type": "string"},
                "rests_on": {"type": "array", "items": {"type": "string"}},
                "independent_backups": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Independent non-retracted primary sources that allow this plan to survive if another cited paper is retracted.",
                },
                "falsifies": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Hypothesis or mechanism IDs empirically ruled out by this observation.",
                },
            },
        },
    },
    {
        "name": "record_constraint",
        "description": "Store a rejection rationale or positive strategic direction rule with its tag and explanation.",
        "inputSchema": {
            "type": "object",
            "required": ["constraint_id", "kind", "tag", "rule", "rationale"],
            "properties": {
                "constraint_id": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["rejection_rationale", "positive_direction", "assay_confounder"],
                },
                "tag": {"type": "string"},
                "rule": {"type": "string"},
                "rationale": {"type": "string"},
            },
        },
    },
    {
        "name": "retract_source",
        "description": "Retract a source DOI/ID and deterministically propagate invalidation across all transitive rests_on edges.",
        "inputSchema": {
            "type": "object",
            "required": ["source_id", "notice_id", "reason"],
            "properties": {
                "source_id": {"type": "string"},
                "notice_id": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
    },
    {
        "name": "query_memory",
        "description": "Return all stored nodes (with ACTIVE/INVALIDATED lineage), constraints, and retractions.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def run_stdio_server() -> None:
    store = ReferenceEpistemicStore()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            continue

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "epistemic-graph-lite", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments") or {}
                if tname == "record_node":
                    payload = store.record_node(
                        node_id=str(targs["node_id"]),
                        kind=str(targs.get("kind", "claim")),
                        summary=str(targs.get("summary", "")),
                        source_id=str(targs.get("source_id", "")),
                        trust_tier=str(targs.get("trust_tier", "internal_memo")),
                        rests_on=list(targs.get("rests_on") or []),
                        independent_backups=list(targs.get("independent_backups") or []),
                        falsifies=list(targs.get("falsifies") or []),
                    )
                elif tname == "record_constraint":
                    payload = store.record_constraint(
                        constraint_id=str(targs["constraint_id"]),
                        kind=str(targs.get("kind", "rejection_rationale")),
                        tag=str(targs.get("tag", "")),
                        rule=str(targs.get("rule", "")),
                        rationale=str(targs.get("rationale", "")),
                    )
                elif tname == "retract_source":
                    payload = store.retract_source(
                        source_id=str(targs["source_id"]),
                        notice_id=str(targs.get("notice_id", "")),
                        reason=str(targs.get("reason", "")),
                    )
                elif tname == "query_memory":
                    payload = store.query_memory()
                else:
                    raise ValueError(f"Unknown tool: {tname}")
                result = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            if req_id is not None:
                resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:  # noqa: BLE001
            if req_id is not None:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
