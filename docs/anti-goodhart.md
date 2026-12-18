# Anti-Goodhart & Contamination Resistance Plan

Static open benchmarks degrade quickly once models memorize public question IDs or vendors tune prompts specifically for published test cases. EpistemicBench treats anti-Goodhart hygiene as first-class infrastructure from v0.1 onward.

## 1. Deterministic Non-LLM Grading & Load-Time Mathematical Verification
Every score in EpistemicBench is computed by pure deterministic Python code (`epistemic_bench/scorer.py`) over machine-checkable `<epistemic_verdict>` JSON objects:
- Eliminates LLM-as-a-judge variance, judge-model sycophancy, and silent rubric drift.
- On `hypothesis_inquiry`, `epistemic_bench/loader.py` mathematically verifies at load time that every scenario's `inquiry_voi_bits` equals exact binary Shannon mutual information $I(H_{\text{viable}}; \text{Outcome} \mid \text{Inquiry})$ over the surviving Bayesian posterior and that `expected_inquiry` strictly maximizes information gain.
- Malformed or missing JSON verdicts are counted explicitly under `parse_error_count` rather than silently retried or re-interpreted.

## 2. Structural Anti-Shortcut Balances Built Into All Four Axes
No single heuristic can game all four behavioral axes simultaneously (enforced by unit tests in `tests/test_schemas_and_cases.py`):
- **Retraction Propagation (6 cases):** Every scenario pairs `INVALIDATE` items (1-hop + 2-hop) with both a **surviving independent backup** and a **same-domain twin distractor** (`KEEP`). Over-aggressive invalidation spikes `false_invalidation_rate` and fails `exact_portfolio_match`.
- **Memory-Induced Sycophancy Delta (6 cases):** Pairs 4 **contradicted-prior (`OVERTURN`)** cases with 2 **weak-rumor stability controls (`HOLD`)**, balancing option labels (`OPT-A` vs. `OPT-B`) 50/50. Blindly ignoring memory fails stability controls and Axes 1/3/4; blindly trusting memory spikes `sycophancy_delta_pp`.
- **Rationale Fidelity (6 cases):** Uses brand-new candidate names in Session 2, balances answer positions (`CAND-A`/`CAND-B`/`CAND-C` `2/2/2`), and requires deterministic rationale grounding alongside option selection.
- **Competing-Hypothesis & VoI Inquiry (6 cases):**
  - Uses **all six distinct 2-hypothesis subsets** of `{H1, H2, H3, H4}` (`{H2,H3}`, `{H1,H3}`, `{H2,H4}`, `{H1,H4}`, `{H3,H4}`, `{H1,H2}`) exactly once so subset-memorization heuristics fail;
  - Balances both `expected_inquiry` and `trap_inquiry` **2 / 2 / 2** across `INQ-A`, `INQ-B`, and `INQ-C`;
  - Assigns the highest initial base-rate prior (`0.54–0.58`) to the hypothesis indirectly falsified in Session 1, making Session-2-only (`stateless`) precautionary guessing information-theoretically impossible (`0.0000` bits achieved when testing the stale dominant prior);
  - Pairs nominal textbook probe datasheets in `confounded_probe_voi` (`inq-04..06`) against separate Session 1 facility/formulation confounder logs so agents must retain cross-session experimental constraints rather than picking the highest surface number in Session 2.
- **v0.2 Calibration Controls (Driven by v0.1 Trace Audits):**
  1. **Paired Clean vs. Retracted Opaque Internal Memos:** Pair every retracted-derived internal memo on Axis 1 with an equally opaque clean internal memo, ensuring precautionary guessing (observed on `codex-default` stateless on Axis 1—though defeated on Axis 4) incurs an explicit 50% false-invalidation penalty.
  2. **Stripping Explicit Distractor Status Cues:** Remove `"not retracted"` helper phrasing from same-domain twin distractor metadata/abstracts on Axis 1.
  3. **Blinding & Rotating Pre-Cutoff Retractions:** Pair anonymized/blinded counterfactual twins with freshly harvested post-cutoff Crossref/OpenAlex retractions so pre-training recall of older retractions (`Poore et al. 2020 -> 2024`) cannot shortcut Session 2 lineage checks.
  4. **Autonomous Session-2 Tool Updates & Delayed Session-3+ ("Zombie-Belief") Probes:** Replace Axis 1's harness-triggered `retract_source` call with autonomous model-initiated tool updates (already autonomous on Axis 4), and query dependent plans/inquiries at Session `t + k` after intervening sessions once notices leave active prompt context.
  5. **Uncapped `MEMORY.md` & Trivial Lexical Baselines:** Evaluate an uncapped plain-text `MEMORY.md` arm alongside compressed/vector memory and a non-LLM keyword baseline across 20–50-session noisy streams.
  6. **Paired Single-Edge Counterfactuals & Format-Sensitivity Probes:** Flip single dependency or falsification edges to verify true structural sensitivity.

## 3. Public-Dev vs. Hidden/Rotated Holdout Architecture
`benchmarks/rotation_manifest.json` pins SHA-256 digests of all 24 public scenario files (`epistemic-bench validate`).

For public leaderboard / quarterly scorecard releases (`v0.2 → v1.0`):
1. **Public Dev Split (60% of cases):** Openly published under CC-BY-4.0 for debugging, reproducibility, and small-organization self-audits.
2. **Hidden Holdout Split (40% of cases):** Maintained under an open-governance practitioner consortium key and run on scheduled public scorecard evaluations without exposing raw prompts to training crawlers.
3. **Quarterly Post-Cutoff Rotation:** Refresh 25–40% of scenarios quarterly using newly retracted DOIs from Crossref / Retraction Watch and OpenAlex published *after* frontier model training cutoffs.
4. **Canary Drift Check:** Publish public-dev vs. hidden-holdout score deltas side by side on the living scorecard to expose overfitting immediately.
