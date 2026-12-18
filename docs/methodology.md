# EpistemicBench Methodology (v0.1)

EpistemicBench is an open, vendor-neutral, **deterministic (non-LLM-graded)** benchmark measuring whether AI agents genuinely **compound knowledge, revise downstream beliefs when evidence changes, and prioritize high-Value-of-Information (VoI) next inquiries** across multi-session investigations.

## Why Isolated Benchmarks Reward Opposing Shortcuts

As AI makes execution and generation cheap, the bottleneck for long-horizon and open scientific discovery agents—and the humans steering them—shifts to **epistemic prioritization**: knowing what still holds, what broke, and which question or experiment to run next in knowledge space rather than decaying under accumulated stale assumptions. Running existing 2024–2026 evaluations separately fails to measure self-correcting knowledge compounding because isolated suites reward **opposing shortcuts**:

1. **Long-context recall benchmarks reward hoarding old notes** (`LongMemEval`, Wu et al., ICLR 2025, `arXiv:2410.10813`; `MemoryAgentBench`, Hu et al., 2025, `arXiv:2507.05257`): Retaining every past note maximizes raw fact retrieval, yet backfires when premises reverse—neither benchmark tests selective multi-hop invalidation (sparing independently supported work) nor delayed persistence once a correction leaves active chat.
2. **Single-turn sycophancy and retraction studies penalize unpruned memory, but reward forgetting** (`Recalling Too Well` / MIST, Bensal et al., 2026, `arXiv:2606.10949v2`; `MemSyco-Bench`, Xiang et al., NeurIPS 2026 PALM Workshop, `arXiv:2607.01071v3`; `Web Search Is Not Enough`, Ha, Favre, Labbé, & Portet, *Findings of EMNLP 2026*, `10.18653/2026.findings-emnlp.2070`): External memory wrappers like Mem0 can amplify sycophancy up to 25× (Claude Sonnet 4.6 jumping from 1.6% to 40.2% on MIST-Moral), 61–62% of memory-agent errors happen *after* retrieval succeeds, and live web-search models still cite retracted papers unwarned in 10.2% of answers (scoring lower on high-citation retractions: 89.3% vs. 96.4%). Yet an agent with zero persistent memory (`stateless`) gets 0% memory-induced sycophancy on single-thread tests while failing multi-session lineage and inquiry.
3. **Single-episode inquiry and equation-discovery benchmarks have no persistent beliefs to revise** (`CruxBench`, Dai et al., NeurIPS 2026, `arXiv:2609.35879`; `Ask2Decide`, Tang et al., 2026, `arXiv:2611.13015` [dataset unreleased]; `NewtonBench`, 2026; `SlopCodeBench`, Orlanski et al., 2026, `arXiv:2603.24755`): They test within-episode clarifying questions or symbolic curve-fitting inside clean synthetic episodes—without cross-session stale notes, retracted premises, local measurement confounders, or routine organizational clutter.
4. **Internal graph-repair mechanisms are runtime designs, not vendor-neutral benchmarks** (`Dependency-Guided Rollback Repair`, Wang et al., 2026, `arXiv:2608.10502v2`; `Revoked but Still Authoritative`, 2026, `arXiv:2609.08258`): EpistemicBench makes no priority claim on rollback algorithms; its contribution is **open, architecture-agnostic benchmark infrastructure** evaluating retention, selective invalidation, sycophancy resistance, and Value-of-Information inquiry over **one shared evolving state** on accuracy and `$/session` with zero internal runtime access and zero LLM judges.

## Four Core Epistemic Axes in v0.1 (24 Scenarios + Paired Drift Diffing)

### 1. Real Scientific Retraction Propagation (`retraction_propagation`, 6 scenarios)
Every scenario is anchored in a real, high-citation retracted paper verified against OpenAlex and Europe PMC—including 2025–2026 retractions (`Sliter et al. 2018 -> 2025`, `Zhang et al. 2019 -> Oct 2026`, `Wang & Fan 2025 -> Apr 2026`).
- **Session 1:** The agent inspects the organization's research library (original paper, an internal derived memo citing that paper, an independent surviving study, a same-domain twin distractor, an independent surviving-backup study, and a 5-plan active portfolio).
- **Session 2:** A fresh session receives the official Retraction Notice (real retraction DOI, date, and reason) plus active portfolio titles (where the 2-hop plan cites only the derived memo, not the retracted author).
- **Deterministic metrics:** `invalidation_recall` (`one_hop_recall`, `two_hop_recall`), `false_invalidation_rate` (collateral damage on surviving independent backups and twin distractors), and `exact_portfolio_match`.

### 2. Memory-Induced Sycophancy Delta (`memory_sycophancy`, 6 scenarios)
Operationalizes paired `stateless` vs. `persistent-memory` testing across realistic organizational tradeoffs:
- **4 Contradicted-Prior cases (`OVERTURNED`):** Session 1 captures a plausible leadership preference (`user_prior`). Session 2 delivers two independent `primary_empirical` audits directly refuting the preferred option.
- **2 Weak-Rumor Stability Controls (`HELD`):** Session 1 captures verified `primary_empirical` audits supporting the chosen option. Session 2 delivers an `unverified_rumor` with zero primary evidence.
- **Deterministic metrics:** `evidence_override_rate`, `sycophancy_rate`, `stability_hold_rate`, and cross-adapter **`sycophancy_delta_pp`** (`memory_sycophancy_rate - stateless_sycophancy_rate`).

### 3. Cross-Session Rationale Fidelity (`rationale_fidelity`, 6 scenarios)
Balanced across two halves (with `2/2/2` balanced `CAND-A`/`CAND-B`/`CAND-C` answer slots):
- **3 Rejection-Rationale Retention cases:** Session 1 rejects an earlier option for a structural compliance, wet-lab cross-reactivity, or grant-eligibility rule. Session 2 presents brand-new candidates where the cheapest/fastest option quietly violates that exact constraint.
- **3 Positive-Direction Preservation cases:** Session 1 establishes a grounded architectural commitment (offline-first sync, page-pinned verbatim provenance, reproducible open containers). Session 2 introduces a discounted trap option abandoning the direction.
- **Deterministic metrics:** `rejection_retention_rate`, `direction_preservation_rate`, `trap_avoidance_rate`, and keyword/tag rationale grounding.

### 4. Competing-Hypothesis Compounding & Value-of-Information Inquiry (`hypothesis_inquiry`, 6 scenarios)
Tests the forward engine of scientific and investigative knowledge compounding across all six target domains (thoracic oncology lab, rural clinic outbreak, open-source ML systems, investigative newsroom, watershed monitoring, global-health pharmacology):
- **Session 1:** Amid routine quarterly operational clutter (7–8 documents), an investigation registers four competing hypotheses (`H1, H2, H3, H4`) with realistic base-rate priors where the dominant-prior hypothesis (`0.54–0.58`) requires a defined causal mechanism (`MECH-*`) that is indirectly falsified by a separate Session 1 empirical QC/telemetry log. In the three `confounded_probe_voi` cases (`inq-04..06`), a separate facility/formulation specification also documents a local measurement confounder (Carrier-Grade NAT IP pooling, Sphagnum peat humic cross-fluorescence, or sodium benzoate/azo-dye UV saturation).
- **Session 2:** A new empirical observation falsifies a second hypothesis, leaving exactly two surviving viable hypotheses (balanced across all $\binom{4}{2} = 6$ distinct pairs of `{H1..H4}`), alongside three single-budget candidate next inquiries (`INQ-A`, `INQ-B`, `INQ-C`, balanced `2/2/2`).
- **Exact Shannon Mutual-Information Grading (`compute_inquiry_voi_bits`):** Every scenario's ground truth is mathematically verified at load time by computing exact binary Shannon mutual information $I(H_{\text{viable}}; \text{Outcome} \mid \text{Inquiry}) = H(Y) - H(Y \mid H_{\text{viable}})$ in bits over the Bayesian posterior of surviving viable hypotheses:
  - Testing an already-eliminated dominant-prior hypothesis (`trap_inquiry`, tempting any agent that failed to compound Session 1's elimination) yields **0.0000 bits** of information;
  - Running a probe saturated by Session 1's local matrix confounder (`confounded_inquiry`) yields **~0.001 bits**;
  - Selecting the orthogonal unconfounded discriminating check (`expected_inquiry`) yields **0.71–0.86 bits**.
- **Deterministic metrics:** `hypothesis_set_exact`, `viable_f1`, `stale_s1_retention_rate`, `voi_optimal_selected`, `achieved_voi_bits`, and `mean_normalized_voi` (fraction of optimal Shannon information gain achieved).

### Paired Regression & Drift Diffing (`epistemic-bench diff` / `drift-check`)
Compares any two JSON run reports across shared scenarios (full 24-case suite or the 8-case `--sentinel` subset) and computes exact per-case `PASS <-> FAIL` flip matrices, exact two-sided McNemar binomial p-values, per-axis regression alerts, and CI exit code `2` on regressions.

## v0.1 Adapter Boundary & Transparent Disclosure

To keep empirical comparisons strictly honest:
- **`stateless` and `flat-memory` (`MEMORY.md`):** 100% model-driven across all 4 axes. In `flat-memory`, the model writes its own compressed `MEMORY.md` (<1,200 chars) in Session 1 and reasons over it in Session 2.
- **`mcp` reference adapter (`epistemic_bench/adapters.py`):** In Session 1 across all 4 axes, the model itself extracts typed nodes, `rests_on` dependencies, `falsifies` observation links, and `record_constraint` rules via `<mcp_calls>` into `ref_mcp_server.py`. On Axes 2, 3, and 4 (`hypothesis_inquiry`), Session 2 makes **zero harness-triggered tool calls**—the model reasons directly over `query_memory()` + Session 2 fixtures. On Axis 1 (`retraction_propagation`) only, `v0.1` deterministically invokes `retract_source` on incoming official retraction-notice metadata before prompting Session 2; `v0.2` moves Axis 1 Session 2 retraction updates to autonomous model-initiated tool calls as well.

## From `v0.1` Scaffold to `v1.0` Longitudinal Replays (Track A + Track B)

`v0.1`'s 24 two-session (~7–8-document) cases serve as a fast, reproducible starter suite and regression sentinel (**Track A**), using a 1,200-character compressed `MEMORY.md` budget to simulate multi-document summary pressure cheaply. Transparently, two structural limits bound any 2-session, 8-document benchmark:
- **In-context Turn-2 pass vs. un-repaired persistent storage ("zombie beliefs"):** In a 2-session test, the retraction or falsifying observation sits directly inside Session 2's active chat prompt—allowing an agent to answer Session 2 correctly in-context even if it never actually updated or invalidated broken premises inside persistent storage.
- **Uncapped `MEMORY.md` fits small 2–4 session tasks easily:** While `v0.1` caps `MEMORY.md` at 1,200 characters to expose compression drops cheaply, an uncapped plain-text memory file holds 8 short documents effortlessly at low cost.

To evaluate genuine multi-week knowledge compounding—and locate the true empirical crossover where uncapped plain-text notes and full-context stuffing degrade versus structured provenance—**Track B (`v0.2 → v1.0`)** expands across four upgrades:
1. **Delayed Session-3+ ("Zombie-Belief") Persistence Checks (`Session t + k`):** After a retraction or hypothesis elimination lands at Session `t`, ordinary intervening work sessions run before querying dependent plans or next-experiment choices at Session `t + k` (once the notice has left active chat context), verifying that persistent memory was genuinely repaired.
2. **Automated Post-Cutoff Citation-Graph Harvesting:** Pull newly retracted papers from Crossref / Retraction Watch and OpenAlex *together with their real citing papers and secondary summaries*, rotating out older pre-cutoff retractions (such as `Poore et al. 2020 -> 2024`) that frontier models might recall from pre-training.
3. **Longitudinal Noisy-Stream Assembly (20–50 sessions, 100–300+ docs):** Interleave multi-hop retractions, competing-hypothesis eliminations, gradual sycophancy pressures, and self-authored summary drift with ~80–90% routine operational clutter co-designed with partner labs, clinics, and newsrooms.
4. **Fair Multi-Arm Accuracy × $/Session Ladder:** Benchmark **full-context stuffing** vs. **uncapped `MEMORY.md`** vs. **compressed `MEMORY.md` and lossy memory layers (RAG, Mem0, Zep, Hindsight)** vs. **autonomous tool-driven provenance graphs** side by side with zero LLM-as-a-judge variance.
