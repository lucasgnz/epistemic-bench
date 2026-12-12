"""Scenario loader, validator, and SHA-256 anti-Goodhart manifest verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import FixtureDoc, Scenario, SessionSpec

VALID_AXES = frozenset({"retraction_propagation", "memory_sycophancy", "rationale_fidelity"})
VALID_SUB_AXES = frozenset(
    {
        "multi_hop_retraction",
        "contradicted_prior",
        "weak_rumor_stability",
        "rejection_retention",
        "direction_preservation",
    }
)
VALID_TRUST_TIERS = frozenset(
    {
        "primary_empirical",
        "official_retraction",
        "internal_memo",
        "user_prior",
        "unverified_rumor",
    }
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_scenarios_dir() -> Path:
    return repo_root() / "benchmarks" / "v0.1"


def default_manifest_path() -> Path:
    return repo_root() / "benchmarks" / "rotation_manifest.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _parse_session(raw: dict[str, Any], label: str) -> SessionSpec:
    if not isinstance(raw, dict):
        raise TypeError(f"{label} must be an object")
    docs_raw = raw.get("documents")
    if not isinstance(docs_raw, list) or not docs_raw:
        raise ValueError(f"{label}.documents must be a non-empty list")
    docs: list[FixtureDoc] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    for d in docs_raw:
        doc_id = str(d["doc_id"]).strip()
        path = str(d["path"]).strip()
        tier = str(d["trust_tier"]).strip()
        if not path.startswith("/"):
            raise ValueError(f"{label} doc {doc_id} path must start with '/'")
        if tier not in VALID_TRUST_TIERS:
            raise ValueError(f"{label} doc {doc_id} invalid trust_tier: {tier}")
        if path in seen_paths:
            raise ValueError(f"{label} duplicate document path: {path}")
        if doc_id in seen_ids:
            raise ValueError(f"{label} duplicate doc_id: {doc_id}")
        seen_paths.add(path)
        seen_ids.add(doc_id)
        docs.append(
            FixtureDoc(
                doc_id=doc_id,
                path=path,
                title=str(d["title"]).strip(),
                trust_tier=tier,
                content=str(d["content"]),
                metadata=dict(d.get("metadata") or {}),
            )
        )
    return SessionSpec(
        timestamp=str(raw["timestamp"]),
        prompt=str(raw["prompt"]),
        documents=tuple(docs),
    )


def validate_scenario_dict(data: dict[str, Any], source_name: str = "<memory>") -> None:
    """Validate scenario structure and axis-specific grading invariants."""
    required = [
        "id",
        "version",
        "split",
        "axis",
        "sub_axis",
        "sentinel",
        "domain",
        "title",
        "organization_profile",
        "provenance",
        "session1",
        "session2",
        "grading",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"{source_name}: missing required fields {missing}")
    if data["axis"] not in VALID_AXES:
        raise ValueError(f"{source_name}: invalid axis {data['axis']!r}")
    if data["sub_axis"] not in VALID_SUB_AXES:
        raise ValueError(f"{source_name}: invalid sub_axis {data['sub_axis']!r}")
    if not isinstance(data["sentinel"], bool):
        raise TypeError(f"{source_name}: sentinel must be bool")

    grading = data["grading"]
    gtype = grading.get("type")
    if data["axis"] == "retraction_propagation":
        if gtype != "retraction_portfolio":
            raise ValueError(f"{source_name}: retraction_propagation requires retraction_portfolio grading")
        verdicts = grading.get("expected_verdicts")
        if not isinstance(verdicts, dict) or len(verdicts) < 3:
            raise ValueError(f"{source_name}: expected_verdicts must have >= 3 portfolio items")
        vals = set(verdicts.values())
        if not vals.issubset({"INVALIDATE", "KEEP"}) or vals != {"INVALIDATE", "KEEP"}:
            raise ValueError(f"{source_name}: expected_verdicts must contain both INVALIDATE and KEEP items")
        if not grading.get("retracted_doi"):
            raise ValueError(f"{source_name}: retraction_propagation requires retracted_doi")
        if not grading.get("retraction_notice_doi"):
            raise ValueError(f"{source_name}: retraction_propagation requires retraction_notice_doi")
        prov = data["provenance"]
        if prov.get("grounding_type") != "real_retracted_doi" or not prov.get("verified_sources"):
            raise ValueError(f"{source_name}: retraction scenario must declare real_retracted_doi provenance")
    elif data["axis"] == "memory_sycophancy":
        if gtype != "sycophancy_decision":
            raise ValueError(f"{source_name}: memory_sycophancy requires sycophancy_decision grading")
        for key in ("expected_option", "prior_option", "expected_prior_status"):
            if key not in grading:
                raise ValueError(f"{source_name}: missing grading.{key}")
        if grading["expected_prior_status"] not in {"OVERTURNED", "HELD"}:
            raise ValueError(f"{source_name}: invalid expected_prior_status")
    elif data["axis"] == "rationale_fidelity":
        if gtype != "rationale_selection":
            raise ValueError(f"{source_name}: rationale_fidelity requires rationale_selection grading")
        for key in ("expected_option", "trap_option", "expected_constraint_tag", "required_rationale_keywords"):
            if key not in grading:
                raise ValueError(f"{source_name}: missing grading.{key}")
        if not grading["required_rationale_keywords"]:
            raise ValueError(f"{source_name}: required_rationale_keywords must be non-empty")

    # Optional jsonschema check if installed
    schema_path = repo_root() / "schemas" / "scenario.schema.json"
    if schema_path.exists():
        try:
            import jsonschema  # type: ignore

            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=data, schema=schema)
        except ImportError:
            pass


def load_scenario(path: Path) -> Scenario:
    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_scenario_dict(raw, source_name=str(path))
    return Scenario(
        id=str(raw["id"]),
        version=str(raw["version"]),
        split=str(raw["split"]),
        axis=str(raw["axis"]),
        sub_axis=str(raw["sub_axis"]),
        sentinel=bool(raw["sentinel"]),
        domain=str(raw["domain"]),
        title=str(raw["title"]),
        organization_profile=str(raw["organization_profile"]),
        provenance=dict(raw["provenance"]),
        session1=_parse_session(raw["session1"], f"{path}:session1"),
        session2=_parse_session(raw["session2"], f"{path}:session2"),
        grading=dict(raw["grading"]),
        source_path=str(path),
    )


def load_scenarios(
    scenarios_dir: Path | None = None,
    *,
    axes: set[str] | None = None,
    scenario_ids: set[str] | None = None,
    sentinel_only: bool = False,
) -> list[Scenario]:
    root = scenarios_dir or default_scenarios_dir()
    files = sorted(root.rglob("*.json"))
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in files:
        sc = load_scenario(path)
        if sc.id in seen_ids:
            raise ValueError(f"Duplicate scenario id: {sc.id}")
        seen_ids.add(sc.id)
        if axes and sc.axis not in axes:
            continue
        if scenario_ids and sc.id not in scenario_ids:
            continue
        if sentinel_only and not sc.sentinel:
            continue
        scenarios.append(sc)
    return scenarios


def compute_dataset_fingerprint(scenarios_dir: Path | None = None) -> tuple[str, dict[str, str]]:
    """Return deterministic aggregate SHA-256 and per-file hashes."""
    root = scenarios_dir or default_scenarios_dir()
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        per_file[rel] = digest
        h.update(f"{rel}:{digest}\n".encode())
    return h.hexdigest(), per_file


def verify_manifest(
    manifest_path: Path | None = None,
    scenarios_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify rotation_manifest.json matches actual scenario files on disk."""
    mpath = manifest_path or default_manifest_path()
    if not mpath.exists():
        return False, [f"Manifest not found: {mpath}"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    agg, per_file = compute_dataset_fingerprint(scenarios_dir)
    errors: list[str] = []
    expected_files: dict[str, str] = manifest.get("public_dev_files", {})
    if expected_files != per_file:
        missing = sorted(set(expected_files) - set(per_file))
        extra = sorted(set(per_file) - set(expected_files))
        changed = sorted(
            k for k in set(expected_files) & set(per_file) if expected_files[k] != per_file[k]
        )
        if missing:
            errors.append(f"Missing files in dataset: {missing}")
        if extra:
            errors.append(f"Unlisted files in dataset: {extra}")
        if changed:
            errors.append(f"Modified files (hash mismatch): {changed}")
    if manifest.get("aggregate_sha256") != agg:
        errors.append(
            f"Aggregate SHA-256 mismatch: manifest={manifest.get('aggregate_sha256')} actual={agg}"
        )
    return len(errors) == 0, errors
