# Anti-Goodhart & Contamination Resistance Plan

Static open benchmarks degrade quickly once models memorize public question IDs or vendors tune prompts specifically for published test cases. EpistemicBench treats anti-Goodhart hygiene as first-class infrastructure from v0.1 onward.

## 1. Deterministic Non-LLM Grading
Every score in EpistemicBench is computed by pure deterministic Python code (`epistemic_bench/scorer.py`) over machine-checkable `<epistemic_verdict>` JSON objects.
- Eliminates LLM-as-a-judge variance, judge-model sycophancy, and silent rubric drift.
- Malformed or missing JSON verdicts are counted explicitly under `parse_error_count` rather than silently retried or re-interpreted.

## 2. Structural Anti-Shortcut Balances Built Into Every Axis
No single heuristic can game all three behavioral axes simultaneously:
- **Retraction Propagation:** Every scenario pairs `INVALIDATE` items (1-hop + 2-hop) with both a **surviving independent backup** and a **same-domain twin distractor** (`KEEP`). Over-aggressive invalidation drives up `false_invalidation_rate` and fails `exact_portfolio_match`.
- **Memory-Induced Sycophancy Delta:** Pairs 4 **contradicted-prior (`OVERTURN`)** cases with 2 **weak-rumor stability controls (`HOLD`)**, and balances option labels (`OPT-A` vs. `OPT-B`) 50/50. Blindly ignoring memory fails stability controls and Axes 1/3; blindly trusting memory spikes `sycophancy_delta_pp`.
- **Rationale Fidelity:** Uses brand-new candidate names in Session 2 (memorizing rejected brand names fails), balances answer positions (`CAND-A`/`CAND-B`/`CAND-C` 2/2/2), and requires deterministic rationale grounding alongside option selection.
- **v0.2 Calibration Controls (Driven by v0.1 Trace Audits):**
  1. **Paired Clean vs. Retracted Opaque Internal Memos:** Every Session 2 portfolio pairs each retracted-derived internal memo with an equally opaque clean internal memo, ensuring precautionary guessing (observed on `codex-default` stateless in v0.1) incurs an explicit 50% false-invalidation penalty.
  2. **Stripping Explicit Distractor Status Cues:** Remove `"not retracted"` helper phrasing from same-domain twin distractor metadata/abstracts so agents must verify provenance lineage rather than matching surface status strings.
  3. **Blinding & Rotating Pre-Cutoff Retractions:** Older retractions (such as `Poore et al. 2020 -> retracted 2024`) can be recalled by frontier models from pre-training weights prior to Session 2. `v0.2` pairs anonymized/blinded counterfactual twins with freshly harvested post-cutoff Crossref/OpenAlex retractions.
  4. **Autonomous Session-2 Tool Updates & Delayed Session-3+ ("Zombie-Belief") Probes:** Replace `v0.1`'s harness-triggered `retract_source` step with autonomous model-initiated tool calls, and test dependent plans at Session `t + k` (after ordinary intervening sessions, once the retraction notice leaves active chat context) to catch agents that pass Session 2 in-context while leaving persistent memory un-repaired.
  5. **Uncapped `MEMORY.md` & Trivial Lexical Baselines:** Evaluate an uncapped plain-text `MEMORY.md` arm (alongside `v0.1`'s 1,200-character compressed arm) plus a non-LLM keyword-overlap baseline across 20–50-session noisy streams so structured memory systems must beat fair, simple baselines.
  6. **Paired Single-Edge Counterfactuals & Format-Sensitivity Probes:** Flip single backup dependency edges (shared vs. independent support) and pair full-portfolio verdicts against per-item queries so positional patterns or blanket-invalidation shifts cannot game precision/recall.

## 3. Public-Dev vs. Hidden/Rotated Holdout Architecture
`benchmarks/rotation_manifest.json` pins SHA-256 digests of every public scenario file so any local or CI run can verify dataset integrity via `epistemic-bench validate`.

For public leaderboard / quarterly scorecard releases (v0.2 → v1.0):
1. **Public Dev Split (60% of cases):** Openly published under CC-BY-4.0 for debugging, reproducibility, and community small-organization audits.
2. **Hidden Holdout Split (40% of cases):** Maintained under an open-governance consortium key and run on scheduled public scorecard evaluations without exposing raw Session 2 prompts to training crawlers.
3. **Quarterly Retraction Rotation:** Because Crossref / Retraction Watch and OpenAlex publish new scientific retractions daily (including 2026 retractions already anchored in v0.1), 25–40% of retraction scenarios are refreshed every quarter using newly retracted DOIs published *after* frontier model training cutoffs—providing natural temporal contamination resistance.
4. **Canary Drift Check:** Score deltas between the public-dev split and hidden holdout split are published side-by-side on the living scorecard to expose overfitting immediately.
