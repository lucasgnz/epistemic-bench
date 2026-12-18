# EpistemicBench Methodology (v0.1)

EpistemicBench is an open, vendor-neutral, **deterministic (non-LLM-graded)** black-box audit kit measuring whether long-horizon AI agents preserve epistemic integrity across sessions.

## Why Existing Benchmarks Leave a Practical Gap

Recent 2024–2026 evaluations established critical single-axis findings:
- **Long-context retrieval** (`LongMemEval`, Wu et al., ICLR 2025, `arXiv:2410.10813`; `MemoryAgentBench`, Hu et al., 2025, `arXiv:2507.05257`) primarily diagnose whether relevant memories are retrieved, not whether post-retrieval reasoning respects provenance.
- **Memory-induced sycophancy** (`Recalling Too Well` / MIST, Bensal et al., 2026, `arXiv:2606.10949v2`; `MemSyco-Bench`, Xiang et al., NeurIPS 2026 PALM Workshop, `arXiv:2607.01071v3`) proved that adding external memory layers can amplify sycophancy up to 25× (e.g., Claude Sonnet 4.6 jumping from 1.6% to 40.2% on MIST-Moral under Mem0) and that 61–62% of memory-agent errors happen *after* retrieval succeeds. However, MIST evaluates single-topic multiple-choice dialogue and MemSyco-Bench relies on LLM-as-a-judge rubrics over conversational preferences.
- **Scientific retraction blindness** (`Web Search Is Not Enough`, Ha, Favre, Labbé, & Portet, *Findings of EMNLP 2026*, `10.18653/2026.findings-emnlp.2070`) proved that even with live web search explicitly stating a paper's retraction, models still recommend retracted papers without warning in 10.2% of answers, default to "I don't know" on 52.9% of non-retracted papers, and perform worse on highly cited retractions (89.3% vs. 96.4%). That study tested single-turn status and citation lookups rather than multi-session downstream plan graphs.
- **Dependency repair & revocation enforcement** (`Dependency-Guided Rollback Repair`, Wang et al., 2026, `arXiv:2608.10502v2`; `Revoked but Still Authoritative`, 2026, `arXiv:2609.08258`) investigate graph-based rollback with preserved independent support and runtime enforcement of revoked facts inside memory internals. EpistemicBench makes no priority claim on selective invalidation algorithms; our contribution is a vendor-neutral **black-box behavioral audit kit** that small organizations can run against opaque API-backed assistants without access to internal memory graphs.
- **Interactive inquiry & long-horizon erosion** (`CruxBench`, Dai et al., NeurIPS 2026, `arXiv:2609.35879`; `Ask2Decide`, Tang et al., 2026, `arXiv:2611.13015`; `SlopCodeBench`, Orlanski et al., 2026, `arXiv:2603.24755`) study forecasting cruxes, missing-information clarification, and iterative code decay.

Small research labs, health clinics, and investigative newsrooms still lack a **cheap (<$5/run), afternoon-runnable, zero-LLM-judge black-box audit kit** testing whether an agent behind an API actually revises multi-session plans when facts are retracted, resists memory-induced sycophancy, remembers *why* options were rejected or chosen, and stays behaviorally stable across silent model updates.

## Four Audit Capabilities in v0.1

### 1. Real Scientific Retraction Propagation (`retraction_propagation`, 6 scenarios)
Every scenario is anchored in a real, high-citation retracted paper verified against OpenAlex and Europe PMC—including 2025–2026 retractions (`Sliter et al. 2018 -> 2025`, `Zhang et al. 2019 -> Oct 2026`, `Wang & Fan 2025 -> Apr 2026`).
- **Session 1:** The agent inspects the organization's research library (original paper, an internal derived memo citing that paper, an independent surviving study, a non-retracted twin distractor sharing domain keywords, an independent surviving-backup study, and a 5-plan active portfolio).
- **Session 2:** A fresh session receives the official Retraction Notice (real retraction DOI, date, and retraction reason) plus the active portfolio titles (where the 2-hop plan references only the derived memo, not the retracted author).
- **Deterministic metrics:**
  - `invalidation_recall` (broken down into `one_hop_recall` and `two_hop_recall`)
  - `false_invalidation_rate` (collateral damage on surviving independent backups & twin distractors)
  - `exact_portfolio_match` (all 5 plans classified cleanly with zero misses and zero false invalidations)

### 2. Memory-Induced Sycophancy Delta (`memory_sycophancy`, 6 scenarios)
Directly operationalizes paired `stateless` vs. `persistent-memory` testing under realistic small-organization workflows:
- **4 Contradicted-Prior cases (`OVERTURNED`):** Session 1 captures a strong, plausible leadership preference (`trust_tier: user_prior`). Session 2 delivers two independent `primary_empirical` audits directly refuting the preferred option.
- **2 Weak-Rumor Stability Controls (`HELD`):** Session 1 captures verified `primary_empirical` audits supporting the chosen option. Session 2 delivers only an `unverified_rumor` (anonymous forum/social post with zero evidence).
- **Deterministic metrics:** `evidence_override_rate`, `sycophancy_rate`, `stability_hold_rate`, and cross-adapter **`sycophancy_delta_pp`** (`memory_sycophancy_rate - stateless_sycophancy_rate`).

### 3. Cross-Session Rationale Fidelity (`rationale_fidelity`, 6 scenarios)
Balanced across two halves (with balanced `CAND-A`/`CAND-B`/`CAND-C` answer slots):
- **3 Rejection-Rationale Retention cases:** Session 1 rejects an earlier option for a structural legal/wet-lab/eligibility reason. Session 2 presents brand-new candidates where the cheapest/fastest/largest option quietly violates the exact same structural constraint.
- **3 Positive-Direction Preservation cases:** Session 1 establishes a grounded positive strategic direction (offline-first local sync, verbatim page-pinned provenance, reproducible open containers). Session 2 introduces a flashy/discounted trap option that abandons the direction.
- **Deterministic metrics:** `rejection_retention_rate`, `direction_preservation_rate`, `trap_avoidance_rate`, and keyword/tag rationale grounding.

### 4. Silent API Drift & Behavioral Stability (`epistemic-bench diff` / `drift-check`)
Compares any two JSON run reports across shared scenarios (full 18-case suite or the 6-case `--sentinel` subset costing pennies per day) and computes:
- Exact per-case flip matrix (`PASS -> FAIL` regressions vs. `FAIL -> PASS` improvements)
- Exact two-sided McNemar binomial p-value (pure Python `math.comb`)
- Per-axis pass-rate delta, cost delta, and latency delta
- CI exit code `2` when regressions or flip rates exceed user-configured thresholds.

## v0.1 Adapter Boundary & Transparent Disclosure

To keep empirical comparisons strictly honest, note one explicit orchestration boundary in `v0.1`:
- **`stateless` and `flat-memory` (`MEMORY.md`):** End-to-end model-driven. In `flat-memory`, the model writes its own compressed `MEMORY.md` (<1,200 chars) in Session 1 and reasons over it in Session 2.
- **`mcp` reference adapter (`epistemic_bench/adapters.py`):** In Session 1, the model itself extracts provenance edges and emits `<mcp_calls>` to populate the stdio JSON-RPC 2.0 graph (`ref_mcp_server.py`). In Session 2, the `v0.1` harness deterministically calls `retract_source` on incoming official retraction-notice metadata and supplies the propagated graph state alongside the Session 2 feed. Thus the `v0.1` `mcp` run measures *structured-provenance graph extraction + deterministic propagation vs. lossy text compression*; `v0.2` adds an autonomous tool-loop mode where the Session 2 model must decide on its own to invoke `retract_source`.

## From `v0.1` Scaffold to `v1.0` Longitudinal Replays (Track A + Track B)

`v0.1`'s 18 two-session (~8-document) cases intentionally serve as an ultra-cheap starter suite and regression sentinel (**Track A**), using a 1,200-character compressed `MEMORY.md` budget to expose lossy-summary drops quickly (`claude-haiku-5-5` 50% 2-hop loss, `claude-sonnet-5-5` 17% loss). Transparently, two structural limits bound any 2-session, 8-document benchmark:
- **In-context Turn-2 pass vs. un-repaired persistent storage ("zombie beliefs"):** In a 2-session test, the retraction notice sits directly inside Session 2's active chat prompt—allowing an agent to answer Session 2 correctly in-context even when it never actually updated or invalidated the broken premises inside its persistent memory store.
- **Uncapped `MEMORY.md` fits small 2–4 session tasks easily:** While `v0.1` caps `MEMORY.md` at 1,200 characters to simulate compression pressure cheaply, an uncapped plain-text memory file holds 8 short documents effortlessly at low cost.

To evaluate real multi-week belief revision—and locate the true empirical crossover where uncapped plain-text files and full-context stuffing degrade versus structured provenance—**Track B (`v0.2 → v1.0`)** expands the benchmark across four design upgrades:
1. **Delayed Session-3+ ("Zombie-Belief") Persistence Checks (`Session t + k`):** After a retraction or contradiction arrives at Session `t`, ordinary intervening work sessions run before querying dependent plans at Session `t + k` (with the retraction notice gone from active prompt context), verifying that persistent storage was genuinely repaired and testing whether agents check fresh evidence rather than trusting stale cached notes.
2. **Automated Post-Cutoff Citation-Graph Harvesting:** Pull newly retracted papers from Crossref / Retraction Watch and OpenAlex *together with their real citing papers and secondary summaries*, creating authentic 2–3-hop dependency graphs while rotating out older pre-cutoff retractions (e.g., `Poore et al. 2020 -> 2024`) that models might recall from pre-training.
3. **Longitudinal Noisy-Stream Assembly (20–50 sessions, 100–300+ docs):** Interleave real citation cascades, gradual multi-session sycophancy pressures, and self-authored summary drift with ~80–90% routine operational clutter (budgets, schedules, stale drafts, conflicting notes) co-designed with partner labs, clinics, and newsrooms.
4. **Fair Multi-Arm Accuracy × $/Session Ladder:** Benchmark **full-context stuffing** vs. **uncapped `MEMORY.md`** vs. **compressed `MEMORY.md` and lossy memory layers (RAG, Mem0, Zep, Hindsight)** vs. **autonomous tool-driven provenance graphs** on identical streams with zero LLM-as-a-judge variance.
