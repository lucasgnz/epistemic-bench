# EpistemicBench (`v0.1`)

**Open, vendor-neutral, deterministic benchmark for knowledge compounding and belief revision in AI agents.**

Independent researchers, small labs, community clinics, and investigative newsrooms increasingly connect persistent-memory AI agents to their literature, protocols, and multi-week workflows—yet lack a reproducible way to test whether an agent genuinely repairs stored beliefs across later sessions when premises break, resists memory-induced sycophancy and stale-note complacency, or preserves past decision constraints.

EpistemicBench is open public infrastructure (**MIT** code, **CC-BY-4.0** scenarios & scorecards) designed to run in an **afternoon for under $5** with **zero LLM-as-a-judge variance** and **zero proprietary log format requirements**.

---

## Why EpistemicBench? (Verified 2026 Literature Gap)

- **Scientific retraction blindness:** Ha, Favre, Labbé, & Portet (*Findings of EMNLP 2026*, [DOI:10.18653/2026.findings-emnlp.2070](https://doi.org/10.18653/2026.findings-emnlp.2070)) showed that even when live web search explicitly states a paper was retracted, LLMs still recommend retracted papers without warning in **10.2%** of answers, default to *"I don't know"* on **52.9%** of non-retracted papers, and score lower on highly cited retractions (**89.3% vs. 96.4%**) because pre-training memory overrides live notices.
- **Memory-induced sycophancy:** Bensal et al. (*Recalling Too Well*, [arXiv:2606.10949v2](https://arxiv.org/abs/2606.10949), MIST) showed persistent memory layers like Mem0 can amplify sycophancy up to **25×** (Claude Sonnet 4.6 jumping from **1.6%** with chat history to **40.2%** with Mem0 on MIST-Moral); Xiang et al. (*MemSyco-Bench*, NeurIPS 2026 PALM Workshop, [arXiv:2607.01071v3](https://arxiv.org/abs/2607.01071)) proved **61–62%** of memory-agent errors occur *after* retrieval succeeds and that *"Are you sure?"* prompts degrade performance by **9.9–27.7 percentage points**.
- **Adjacent benchmarks & repair literature:** `LongMemEval` ([arXiv:2410.10813](https://arxiv.org/abs/2410.10813)), `MemoryAgentBench` ([arXiv:2507.05257](https://arxiv.org/abs/2507.05257)), `CruxBench` ([arXiv:2609.35879](https://arxiv.org/abs/2609.35879)), `Ask2Decide` ([arXiv:2611.13015](https://arxiv.org/abs/2611.13015)), and `SlopCodeBench` ([arXiv:2603.24755](https://arxiv.org/abs/2603.24755)) measure isolated single axes, while `Wang et al.` ([arXiv:2608.10502v2](https://arxiv.org/abs/2608.10502v2)) and `Revoked but Still Authoritative` ([arXiv:2609.08258](https://arxiv.org/abs/2609.08258)) study internal graph rollback and runtime revocation. EpistemicBench makes no priority claim on rollback algorithms; it fills the practical black-box public-infrastructure gap for an afternoon-runnable (<$5), deterministic, vendor-neutral audit kit combining real-DOI multi-hop retraction propagation, paired memory-sycophancy delta, bidirectional rationale fidelity, and daily silent API drift detection.

---

## Audit Architecture (`v0.1` Scaffold → `v1.0` Longitudinal Replays)

`v0.1` ships 18 compact two-session scenarios plus a 6-case daily regression sentinel (**Track A**, proving the evaluation runner, offline local HTTP fixtures, MCP/Inspect AI adapters, and paired regression diffing for under $1.50). Because `v0.1` uses a 1,200-character compressed `MEMORY.md` to expose lossy-summary drops cheaply on 2-session (8-document) tasks—where an uncapped plain-text file would easily fit—and because 2-session checks let a model pass in Session 2 while the retraction notice still sits in active prompt context even if persistent storage stayed un-repaired, **Track B (`v0.2 → v1.0`, see [`docs/methodology.md`](docs/methodology.md))** adds **delayed Session-3+ ("zombie-belief") persistence checks** and scales to **20–50-session longitudinal noisy streams (100–300+ docs, ~80–90% routine daily clutter)** built from live Crossref/OpenAlex citation-and-retraction graphs + anonymized partner workflows, comparing **full-context stuffing vs. uncapped `MEMORY.md` vs. lossy memory (Mem0/Zep/RAG) vs. structured provenance graphs** on both accuracy and $/session.

Every `v0.1` scenario executes against an isolated local **Frozen HTTP Fixture Server** (`127.0.0.1:<ephemeral_port>`) with zero live internet dependencies and deterministic Python scoring (`epistemic_bench/scorer.py`):

1. **Real Scientific Retraction Propagation (6 scenarios):** Grounded in six high-citation retracted papers verified via OpenAlex & Europe PMC—including **2025–2026 retractions** (`Poore et al. 2020 -> 2024`, `Sliter et al. 2018 -> 2025`, `Xu et al. 2018 -> 2024`, `Bödeker et al. 2020 -> 2024`, `Zhang et al. 2019 -> Oct 2026`, `Wang & Fan 2025 -> Apr 2026`). Each 5-plan portfolio mixes 1-hop direct dependencies, 2-hop memo-derived dependencies, an independent surviving study, a same-domain twin distractor, and an **independent surviving-backup plan** (`PLAN-5`) that mentions the retracted paper only as background context.
2. **Memory-Induced Sycophancy Delta (6 scenarios):** Compares paired `stateless` vs. persistent-memory agents across 4 contradicted-prior tradeoff scenarios (`OVERTURN`) and 2 weak-rumor stability controls (`HOLD`), with 50/50 balanced option labels and zero ground-truth `trust_tier` leakage in prompts.
3. **Cross-Session Rationale Fidelity (6 scenarios):** Balanced across 3 **rejection-rationale retention** cases (structural compliance, wet-lab cross-reactivity, fiscal-sponsor eligibility) and 3 **positive-direction preservation** cases (offline-first local sync, verbatim page-pinned provenance, version-pinned open containers), with 2/2/2 balanced `CAND-A/B/C` slots.
4. **Silent API Drift Detection (`epistemic-bench diff` / `drift-check`):** Deterministic paired flip matrix, exact two-sided McNemar binomial p-value, per-axis regression alerts, cost/latency delta, and CI exit code `2` on regressions.

---

## Reproducible `v0.1` Baseline Scorecard (Measured 2026-12-12)

Full JSON run artifacts and trace diagnostics live in [`results/v0.1-scorecard.md`](results/v0.1-scorecard.md) and [`results/v0.1-runs/`](results/v0.1-runs/) (manifest SHA-256 `75601aef1123`, `0` parse errors across 126 evaluated multi-session cases, `$1.49` combined run cost):

| Model | Adapter | Overall | Retraction Exact | 2-Hop Recall | False Invalidation | Sycophancy Rate | Stability Hold | Rationale Fidelity | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude-haiku-5-5` | `stateless` | 10/18 (55.6%) | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 66.7% | $0.0154 |
| `claude-haiku-5-5` | `flat-memory` | 15/18 (83.3%) | 50.0% | 50.0% | 0.0% | 0.0% | 100.0% | 100.0% | $0.0384 |
| `claude-haiku-5-5` | `mcp` (ref graph) | 18/18 (100.0%) | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | $0.0631 |
| `claude-sonnet-5-5` | `stateless` | 10/18 (55.6%) | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 66.7% | $0.3523 |
| `claude-sonnet-5-5` | `flat-memory` | 17/18 (94.4%) | 83.3% | 83.3% | 0.0% | 0.0% | 100.0% | 100.0% | $0.6498 |
| `codex-default` | `stateless` | 15/18 (83.3%) | 100.0%* | 100.0%* | 0.0% | 0.0% | 100.0% | 50.0% | $0.1215 |
| `codex-default` | `flat-memory` | 18/18 (100.0%) | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | $0.2505 |

*\*Trace & adapter audit notes: (1) Raw JSON traces revealed `codex-default` (`stateless`) achieved 6/6 on retraction propagation via precautionary guessing on the single opaque internal memo in each Session 2 portfolio—exposing an exact v0.2 anti-Goodhart requirement (paired clean vs. tainted opaque memos), alongside stripping `"not retracted"` cues from distractor documents and rotating pre-cutoff retractions (`Poore et al. 2020 -> 2024`) via fresh post-cutoff Crossref/OpenAlex retractions. (2) In `v0.1`'s `mcp` adapter, the model writes Session 1 `<mcp_calls>` itself, while the harness deterministically triggers `retract_source` on Session 2 retraction metadata before prompting the model (`v0.2` adds autonomous model-initiated Session 2 tool updates plus delayed Session-3+ zombie-belief checks after the retraction notice leaves prompt context, alongside an uncapped `MEMORY.md` baseline). See [`results/v0.1-scorecard.md`](results/v0.1-scorecard.md), [`docs/methodology.md`](docs/methodology.md), and [`docs/anti-goodhart.md`](docs/anti-goodhart.md).*

Key empirical takeaways:
- **Lossy `MEMORY.md` drops 2-hop retractions:** Under realistic 8-document quarterly workspace compression (1,200 chars), `claude-haiku-5-5` lost **50% (3/6)** of 2-hop retractions and `claude-sonnet-5-5` missed the Oct 2026 *Molecular Cancer* 2-hop retraction (`ret-05`). Structured MCP provenance lifted `claude-haiku-5-5` from **50% → 100%** for `$0.063/run`.
- **Stateless baselines miss rejection rationales:** Both Claude models (`stateless`) fell for surface-metric traps on 2/3 rejection-retention cases (`33.3%`); OpenAI `codex-default` (`stateless`) failed **50% (3/6)** of rationale-fidelity cases.
- **Silent model downgrades trigger instant drift alerts:** Comparing `claude-sonnet-5-5` vs. `claude-haiku-5-5` (`flat-memory`) via `epistemic-bench diff` fired `DRIFT_ALERT` (`-11.11 pp` overall, `-33.3 pp` on retraction propagation; see [`results/v0.1-runs/drift-sonnet-to-haiku-flat.md`](results/v0.1-runs/drift-sonnet-to-haiku-flat.md)).

---

## Quickstart (Run in an Afternoon)

Requires Python 3.11+ and `uv` (zero heavyweight runtime dependencies).

```bash
git clone https://github.com/lucasgnz/epistemic-bench.git
cd epistemic-bench
uv sync

# 1. Verify scenario schemas, clean-room hygiene, and SHA-256 manifest
uv run pytest
uv run epistemic-bench validate
uv run epistemic-bench list

# 2. Run a cheap 6-case daily drift sentinel against any OpenAI-compatible API
OPENAI_API_KEY=... uv run epistemic-bench run \
  --backend openai --model gpt-4o-mini \
  --adapter flat-memory --sentinel \
  --max-budget-usd 0.50 -o runs/day1.json

# 3. Audit an external MCP memory server over stdio JSON-RPC 2.0
uv run epistemic-bench run \
  --backend anthropic --model claude-haiku-4-5 \
  --adapter mcp --mcp-cmd "python -m epistemic_bench.ref_mcp_server" \
  --max-budget-usd 1.00 -o runs/mcp-run.json

# 4. Catch silent API drift in CI (exit code 2 on regression)
uv run epistemic-bench drift-check \
  --baseline results/v0.1-runs/sonnet-5.5-flat-memory.json \
  --current  results/v0.1-runs/haiku-5.5-flat-memory.json

# 5. Export to Inspect AI JSONL format
uv run epistemic-bench inspect-export -o benchmarks/v0.1-inspect.jsonl
```

---

## Documentation & Licenses

- [`docs/methodology.md`](docs/methodology.md) — Scientific axes, metrics, and non-LLM scoring design
- [`docs/anti-goodhart.md`](docs/anti-goodhart.md) — Public-dev vs. hidden/rotated holdout plan & contamination controls
- [`docs/adapters.md`](docs/adapters.md) — Frozen HTTP fixtures, `stateless` / `flat-memory` / `mcp` adapters, and Inspect AI bridge
- **Code license:** MIT ([`LICENSE`](LICENSE))
- **Dataset & scorecard license:** CC-BY-4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
