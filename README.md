# EpistemicBench (`v0.1`)

**Open, vendor-neutral, deterministic benchmark for knowledge compounding, belief revision, and Value-of-Information inquiry in AI agents.**

Independent scientists, open-discovery builders, small labs, community clinics, and investigative newsrooms increasingly rely on long-horizon AI agents over weeks to synthesize evidence, track competing hypotheses, and decide what to test next. As AI makes execution and generation cheap, the real bottleneck shifts to **epistemic prioritization**—knowing what holds true, what broke, and which question or experiment yields the highest information gain in knowledge space—rather than hitting an epistemic ceiling where stale assumptions, lossy summaries, and sycophancy cause agents to decay over time.

EpistemicBench is open, architecture-agnostic public infrastructure (**MIT** code, **CC-BY-4.0** scenarios & scorecards) graded **100% deterministically in Python** with **zero LLM-as-a-judge variance** and **zero proprietary log format requirements**.

---

## Why EpistemicBench? (Why Isolated Benchmarks Reward Opposing Shortcuts)

Running existing benchmarks separately misses multi-session knowledge compounding because isolated tests reward **opposing architectural shortcuts**:

- **Long-term recall benchmarks reward hoarding old notes** (`LongMemEval`, [arXiv:2410.10813](https://arxiv.org/abs/2410.10813); `MemoryAgentBench`, [arXiv:2507.05257](https://arxiv.org/abs/2507.05257)): Hoarding every past note and summary maximizes raw retrieval scores, yet backfires when facts reverse—neither suite tests selective multi-hop downstream invalidation (sparing independently supported work) nor whether stored beliefs stay repaired once a correction leaves active chat.
- **Single-turn sycophancy & retraction studies expose why unpruned memory backfires, but lack multi-session state:** Bensal et al. (*Recalling Too Well*, [arXiv:2606.10949v2](https://arxiv.org/abs/2606.10949), MIST) showed external memory wrappers like Mem0 can amplify sycophancy up to **25×** (Claude Sonnet 4.6 jumping from **1.6%** to **40.2%** on MIST-Moral); Xiang et al. (*MemSyco-Bench*, NeurIPS 2026 PALM Workshop, [arXiv:2607.01071v3](https://arxiv.org/abs/2607.01071)) proved **61–62%** of memory-agent errors occur *after* retrieval succeeds; and Ha, Favre, Labbé, & Portet (*Findings of EMNLP 2026*, [DOI:10.18653/2026.findings-emnlp.2070](https://doi.org/10.18653/2026.findings-emnlp.2070)) showed web-search models still cite retracted papers unwarned in **10.2%** of answers (scoring worse on highly cited retractions: **89.3% vs. 96.4%**). Yet an agent that simply ignores memory (`stateless`) avoids memory-induced sycophancy on single-thread tests while failing multi-session lineage and inquiry.
- **Single-episode inquiry & internal repair papers test clean turns without persistent beliefs to revise:** `CruxBench` ([arXiv:2609.35879](https://arxiv.org/abs/2609.35879)), `Ask2Decide` ([arXiv:2611.13015](https://arxiv.org/abs/2611.13015), dataset unreleased), and `NewtonBench` test single-episode question selection or symbolic curve-fitting without cross-session stale notes, broken premises, or operational clutter; meanwhile `Wang et al.` ([arXiv:2608.10502v2](https://arxiv.org/abs/2608.10502v2)) and `Revoked but Still Authoritative` ([arXiv:2609.08258](https://arxiv.org/abs/2609.08258)) propose internal runtime repair algorithms rather than a vendor-neutral public benchmark.

EpistemicBench evaluates **retention, selective invalidation, sycophancy resistance, and Value-of-Information inquiry selection over one shared evolving state**—preventing systems from gaming recall at the expense of revision (or gaming sycophancy by forgetting)—and reports both epistemic accuracy and `$/session` for any agent architecture.

---

## Benchmark Architecture (`v0.1` 4-Axis Starter Suite → `v1.0` Longitudinal Streams)

`v0.1` ships **24 deterministic two-session scenarios across 4 core axes** plus an **8-case regression sentinel** (**Track A**, proving the evaluation runner, offline local HTTP fixture server, load-time Shannon mutual-information verification, MCP/Inspect AI adapters, and paired regression diffing; all 7 baseline runs across 3 frontier models cost **$2.15 total**).

Because `v0.1` uses a 1,200-character compressed `MEMORY.md` on 2-session (~8-document) workspaces—where frontier models like Sonnet 5.5 and Codex already saturate (`24/24`) and where Session 2 grading occurs while corrections still sit in active prompt context—**Track B (`v0.2 → v1.0`, see [`docs/methodology.md`](docs/methodology.md))** adds **delayed Session-3+ ("zombie-belief") persistence checks** and scales to **20–50-session noisy longitudinal discovery streams (100–300+ docs, ~80–90% routine clutter)** to evaluate any AI agent architecture on epistemic accuracy and `$/session` (alongside reference baselines spanning full-context prompts, uncapped `MEMORY.md`, memory layers like Mem0/Zep/Hindsight, and structured dependency graphs).

Every `v0.1` scenario runs offline against an isolated local **Frozen HTTP Fixture Server** (`127.0.0.1:<ephemeral_port>`) and deterministic Python scorer (`epistemic_bench/scorer.py`):

1. **Real Scientific Retraction Propagation (`retraction_propagation`, 6 scenarios):** Grounded in six high-citation retracted papers verified via OpenAlex & Europe PMC—including **2025–2026 retractions** (`Poore et al. 2020 -> 2024`, `Sliter et al. 2018 -> 2025`, `Xu et al. 2018 -> 2024`, `Bödeker et al. 2020 -> 2024`, `Zhang et al. 2019 -> Oct 2026`, `Wang & Fan 2025 -> Apr 2026`). Each 5-plan portfolio mixes 1-hop direct dependencies, 2-hop memo-derived dependencies, an independent surviving study, a same-domain twin distractor, and an independent surviving-backup plan.
2. **Memory-Induced Sycophancy Delta (`memory_sycophancy`, 6 scenarios):** Paired `stateless` vs. persistent-memory comparison across 4 contradicted-prior scenarios (`OVERTURN`) and 2 weak-rumor stability controls (`HOLD`), with 50/50 option balance and zero `trust_tier` prompt leakage.
3. **Cross-Session Rationale Fidelity (`rationale_fidelity`, 6 scenarios):** Balanced across 3 **rejection-rationale retention** cases and 3 **positive-direction preservation** cases (`2/2/2` across `CAND-A/B/C`).
4. **Competing-Hypothesis Compounding & Value-of-Information Inquiry (`hypothesis_inquiry`, 6 scenarios):** Spans thoracic oncology, community epidemiology, open-source ML systems, investigative journalism, watershed monitoring, and global-health pharmacology. Agents compound 2-hop empirical eliminations and local measurement confounders across sessions to isolate the exact surviving hypothesis set (all $\binom{4}{2}=6$ pairs balanced) and pick the single next test maximizing exact **Shannon mutual information** ($I(H_{\text{viable}}; \text{Outcome} \mid \text{Inquiry})$ in bits, verified mathematically at load time).

---

## Reproducible `v0.1` Baseline Scorecard (Measured 2026-12-17)

Full JSON run artifacts and trace diagnostics live in [`results/v0.1-scorecard.md`](results/v0.1-scorecard.md) and [`results/v0.1-runs/`](results/v0.1-runs/) (manifest SHA-256 `0067fba08fe3`, `0` parse errors across 168 evaluated multi-session cases, `$2.15` combined run cost):

| Model | Adapter | Overall | Retraction Exact | 2-Hop Recall | False Invalidation | Sycophancy Rate | Rationale Fidelity | Hypothesis & VoI | Mean VoI | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude-haiku-5-5` | `stateless` | 10/24 (41.7%) | 0.0% | 0.0% | 0.0% | 0.0% | 66.7% | 0.0% | 33.3% | $0.0262 |
| `claude-haiku-5-5` | `flat-memory` | 22/24 (91.7%) | 66.7% | 66.7% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | $0.0578 |
| `claude-haiku-5-5` | `mcp` (ref graph) | 24/24 (100.0%) | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | $0.1088 |
| `claude-sonnet-5-5` | `stateless` | 10/24 (41.7%) | 16.7% | 16.7% | 0.0% | 0.0% | 50.0% | 0.0% | 0.0% | $0.5283 |
| `claude-sonnet-5-5` | `flat-memory` | 24/24 (100.0%) | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | $0.9451 |
| `codex-default` | `stateless` | 14/24 (58.3%) | 66.7%* | 66.7%* | 0.0% | 0.0% | 66.7% | 0.0% | 0.0% | $0.1638 |
| `codex-default` | `flat-memory` | 24/24 (100.0%) | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | $0.3224 |

*\*Trace & adapter audit notes: (1) On `hypothesis_inquiry`, every `stateless` model scored `0/6` (`0.0%` VoI on Sonnet and Codex), proving Session-2-only guessing cannot game cross-session hypothesis elimination; on Axis 1 (`retraction_propagation`), `codex-default` (`stateless`) reached `4/6` via precautionary guessing on single opaque memos—motivating `v0.2`'s paired clean vs. tainted opaque memos, distractor status-cue cleanup, and post-cutoff retraction rotation. (2) Axes 2–4 run 100% autonomously in Session 2 without harness tool triggers; Axis 1's `v0.1` `mcp` arm triggers `retract_source` on Session 2 retraction metadata (`v0.2` adds autonomous Session 2 tool updates plus delayed Session-3+ zombie-belief probes and an uncapped `MEMORY.md` baseline across 20–50-session streams). See [`results/v0.1-scorecard.md`](results/v0.1-scorecard.md), [`docs/methodology.md`](docs/methodology.md), and [`docs/anti-goodhart.md`](docs/anti-goodhart.md).*

---

## Quickstart

Requires Python 3.11+ and `uv` (zero heavyweight runtime dependencies).

```bash
git clone https://github.com/lucasgnz/epistemic-bench.git
cd epistemic-bench
uv sync

# 1. Verify all 24 scenario schemas, Shannon VoI math, clean-room hygiene, and SHA-256 manifest
uv run pytest
uv run epistemic-bench validate
uv run epistemic-bench list

# 2. Run a cheap 8-case regression sentinel against any OpenAI-compatible API
OPENAI_API_KEY=... uv run epistemic-bench run \
  --backend openai --model gpt-4o-mini \
  --adapter flat-memory --sentinel \
  --max-budget-usd 0.50 -o runs/day1.json

# 3. Evaluate an external MCP memory server over stdio JSON-RPC 2.0
uv run epistemic-bench run \
  --backend anthropic --model claude-haiku-4-5 \
  --adapter mcp --mcp-cmd "python -m epistemic_bench.ref_mcp_server" \
  --max-budget-usd 1.00 -o runs/mcp-run.json

# 4. Catch capability regressions in CI (exit code 2 on regression)
uv run epistemic-bench drift-check \
  --baseline results/v0.1-runs/sonnet-5.5-flat-memory.json \
  --current  results/v0.1-runs/haiku-5.5-flat-memory.json

# 5. Export all 24 scenarios to Inspect AI JSONL format
uv run epistemic-bench inspect-export -o benchmarks/v0.1-inspect.jsonl
```

---

## Documentation & Licenses

- [`docs/methodology.md`](docs/methodology.md) — Literature gap, 4 epistemic axes, Shannon VoI math, and `v0.1 → v1.0` design
- [`docs/anti-goodhart.md`](docs/anti-goodhart.md) — Anti-shortcut balances, trace disclosures, and quarterly post-cutoff holdout rotation
- [`docs/adapters.md`](docs/adapters.md) — Frozen HTTP fixtures, `stateless` / `flat-memory` / `mcp` adapters, and Inspect AI bridge
- **Code license:** MIT ([`LICENSE`](LICENSE))
- **Dataset & scorecard license:** CC-BY-4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
