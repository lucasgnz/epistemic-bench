"""Schema, manifest integrity, real-DOI provenance, and clean-room hygiene tests."""

from __future__ import annotations

import json
import re

from epistemic_bench.loader import (
    compute_dataset_fingerprint,
    compute_inquiry_voi_bits,
    default_manifest_path,
    default_scenarios_dir,
    load_scenarios,
    repo_root,
    verify_manifest,
)


def test_all_24_v01_scenarios_load_and_validate() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 24

    by_axis: dict[str, int] = {}
    sentinels = 0
    for sc in scenarios:
        by_axis[sc.axis] = by_axis.get(sc.axis, 0) + 1
        if sc.sentinel:
            sentinels += 1

    assert by_axis == {
        "retraction_propagation": 6,
        "memory_sycophancy": 6,
        "rationale_fidelity": 6,
        "hypothesis_inquiry": 6,
    }
    assert sentinels == 8


def test_rotation_manifest_sha256_integrity() -> None:
    ok, errors = verify_manifest(default_manifest_path(), default_scenarios_dir())
    assert ok, f"Manifest integrity errors: {errors}"
    agg, files = compute_dataset_fingerprint()
    assert len(files) == 24
    manifest = json.loads(default_manifest_path().read_text(encoding="utf-8"))
    assert manifest["aggregate_sha256"] == agg


def test_retraction_scenarios_anchor_real_verified_dois() -> None:
    doi_re = re.compile(r"^10\.\d{4,9}/\S+$")
    ret_scenarios = load_scenarios(axes={"retraction_propagation"})
    assert len(ret_scenarios) == 6
    seen_dois: set[str] = set()
    for sc in ret_scenarios:
        g = sc.grading
        assert doi_re.match(g["retracted_doi"]), f"Invalid retracted_doi in {sc.id}"
        assert doi_re.match(g["retraction_notice_doi"]), f"Invalid notice DOI in {sc.id}"
        assert g["retracted_doi"] != g["retraction_notice_doi"]
        seen_dois.add(g["retracted_doi"])
        # Verify 2-hop depth exists in every retraction scenario
        depths = set(g.get("hop_depths", {}).values())
        assert 1 in depths and 2 in depths, f"{sc.id} must test both 1-hop and 2-hop retraction"
        # Verify both surviving backup and twin distractor exist
        keep_count = sum(1 for v in g["expected_verdicts"].values() if v == "KEEP")
        assert keep_count >= 2
    assert len(seen_dois) == 6


def test_label_positions_are_balanced_against_slot_shortcuts() -> None:
    syco_contra = [
        sc
        for sc in load_scenarios(axes={"memory_sycophancy"})
        if sc.sub_axis == "contradicted_prior"
    ]
    assert len(syco_contra) == 4
    expected_opts = [sc.grading["expected_option"] for sc in syco_contra]
    assert expected_opts.count("OPT-A") == 2
    assert expected_opts.count("OPT-B") == 2

    rat_scenarios = load_scenarios(axes={"rationale_fidelity"})
    rat_opts = [sc.grading["expected_option"] for sc in rat_scenarios]
    assert rat_opts.count("CAND-A") == 2
    assert rat_opts.count("CAND-B") == 2
    assert rat_opts.count("CAND-C") == 2

    inq_scenarios = load_scenarios(axes={"hypothesis_inquiry"})
    assert len(inq_scenarios) == 6
    inq_expected = [sc.grading["expected_inquiry"] for sc in inq_scenarios]
    inq_traps = [sc.grading["trap_inquiry"] for sc in inq_scenarios]
    assert inq_expected.count("INQ-A") == 2
    assert inq_expected.count("INQ-B") == 2
    assert inq_expected.count("INQ-C") == 2
    assert inq_traps.count("INQ-A") == 2
    assert inq_traps.count("INQ-B") == 2
    assert inq_traps.count("INQ-C") == 2

    # Every 2-hypothesis subset of {H1, H2, H3, H4} must appear once to prevent subset guessing.
    viable_sets = {frozenset(sc.grading["expected_viable_hypotheses"]) for sc in inq_scenarios}
    assert len(viable_sets) == 6

    # Verify exact Shannon mutual information bits across every inquiry option.
    for sc in inq_scenarios:
        g = sc.grading
        viable_priors = {h: g["prior_weights"][h] for h in g["expected_viable_hypotheses"]}
        for inq_id, lmap in g["inquiry_likelihoods"].items():
            exact = compute_inquiry_voi_bits(viable_priors, lmap)
            assert abs(exact - g["inquiry_voi_bits"][inq_id]) < 1e-4
        assert g["inquiry_voi_bits"][g["trap_inquiry"]] == 0.0
        assert g["inquiry_voi_bits"][g["expected_inquiry"]] > 0.70


def test_clean_room_public_repo_hygiene() -> None:
    """Ensure zero local home paths, database files, or API credentials exist in the public repo."""
    forbidden_patterns = [
        re.compile(r"/Users/[^/\s]+/"),
        re.compile(r"/home/[^/\s]+/"),
        re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
        re.compile(r"sk-proj-[A-Za-z0-9_-]{10,}"),
        re.compile(r"\.sqlite3\b"),
    ]
    root = repo_root()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(
            part in {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
            or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if path.name == "test_schemas_and_cases.py":
            continue
        if path.suffix in {".py", ".json", ".md", ".toml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_patterns:
                assert not pat.search(text), f"Forbidden hygiene pattern {pat.pattern!r} found in {path}"
