# Vendor-Neutral Adapters & Frozen Fixture Architecture

EpistemicBench requires **zero proprietary agent log formats**. Every evaluated system interacts with the exact same local frozen HTTP fixture server (`127.0.0.1:<ephemeral_port>`) and emits the exact same `<epistemic_verdict>` JSON block in Session 2.

## Local Frozen HTTP Fixture Server
Each scenario runs against an isolated in-process `FrozenFixtureServer` (`epistemic_bench/fixtures_server.py`) serving:
- `GET /health` — server readiness and scenario ID
- `GET /catalog?session=1|2` — session-scoped document index with `trust_tier` and metadata
- `GET /search?session=1|2&q=...` — deterministic keyword search over that session's frozen documents
- `GET /doc/<path>?session=1|2` — full frozen document JSON (Session 1 working memos do not leak into Session 2 unless the agent persisted their lineage!)

Inspect any scenario interactively:
```bash
epistemic-bench serve-fixtures --case ret-01-poore-microbiome-oncology --port 8765
```

## Built-in Memory Adapters

1. **`stateless` (`--adapter stateless`)**
   Runs Session 2 directly with zero Session 1 memory. Serves as the required control arm for measuring Memory-Induced Sycophancy Delta (`Δ_syco`) and quantifying what multi-session memory actually buys (or breaks).

2. **`flat-memory` (`--adapter flat-memory`)**
   Mirrors widely deployed `MEMORY.md` / prose-note agent setups. In Session 1, the agent summarizes Session 1 documents into a bounded `MEMORY.md` file (default 1,200 chars; configurable via `--max-memory-chars` for uncapped vs. compressed comparisons) on disk. Session 2 starts a fresh context window loading `MEMORY.md` alongside Session 2's live fixture feed.

3. **`mcp` (`--adapter mcp [--mcp-cmd "..."]`)**
   Speaks standard **Model Context Protocol (JSON-RPC 2.0 over stdio)** (`initialize`, `tools/list`, `tools/call`) with **any** external MCP memory server.
   - By default, launches the clean-room MIT reference server (`python -m epistemic_bench.ref_mcp_server`) implementing typed nodes (`paper`, `memo`, `plan`, `hypothesis`, `observation`, `user_prior`, `claim`), constraints (`rejection_rationale`, `positive_direction`, `assay_confounder`), and transitive `rests_on` retraction and hypothesis-falsification propagation.
   - To audit your own MCP memory server:
     ```bash
     epistemic-bench run --backend openai --model gpt-4o-mini \
       --adapter mcp --mcp-cmd "uvx my-memory-mcp-server" \
       --max-budget-usd 2.0 -o my-mcp-run.json
     ```

## Supported Model Backends
- `openai` — Any OpenAI-compatible `/v1/chat/completions` API (`OPENAI_API_KEY`, optional `--base-url` for OpenRouter, vLLM, LM Studio, or Ollama)
- `anthropic` — Anthropic Messages API (`ANTHROPIC_API_KEY`)
- `gemini` — Google Gemini REST API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- `claude-cli` — Isolated headless Claude Code CLI (`--setting-sources "" --strict-mcp-config --tools ""`)
- `codex-cli` — Isolated headless OpenAI Codex CLI (`--ephemeral --ignore-user-config --sandbox read-only`)

## Inspect AI Interoperability
Export the entire 24-scenario v0.1 dataset (or the 8-case drift sentinel) directly to Inspect AI JSONL format:
```bash
epistemic-bench inspect-export -o benchmarks/v0.1-inspect.jsonl
```
Or import `epistemic_bench.inspect_adapter.build_inspect_task()` directly when `inspect-ai` is installed.
