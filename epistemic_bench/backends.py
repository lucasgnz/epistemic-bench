"""Pluggable LLM backends with hard spend caps and exact usage tracking.

Zero heavyweight SDK dependencies: HTTP API backends use Python's stdlib
urllib, and local CLI backends (Claude Code, Codex) execute strictly isolated
from user settings and personal MCP configurations.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from .models import LLMResponse, LLMUsage

# Approximate list prices per 1M tokens (USD) used when APIs don't return cost directly.
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.6": (2.50, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    """Estimate USD cost from token counts using published list rates."""
    key = model.lower()
    in_rate, out_rate = (1.00, 5.00)
    for prefix, rates in MODEL_PRICING_PER_MTOK.items():
        if prefix in key:
            in_rate, out_rate = rates
            break
    billable_in = max(0, input_tokens - cached_tokens)
    cached_cost = (cached_tokens / 1_000_000.0) * (in_rate * 0.1)
    return (billable_in / 1_000_000.0) * in_rate + cached_cost + (output_tokens / 1_000_000.0) * out_rate


class BudgetExceededError(RuntimeError):
    """Raised when cumulative run spend would exceed --max-budget-usd."""


@dataclass
class BudgetTracker:
    limit_usd: float
    spent_usd: float = 0.0

    def check_before_call(self) -> None:
        if self.limit_usd > 0 and self.spent_usd >= self.limit_usd:
            raise BudgetExceededError(
                f"Budget ceiling reached: spent ${self.spent_usd:.4f} >= limit ${self.limit_usd:.4f}"
            )

    def remaining_usd(self) -> float:
        if self.limit_usd <= 0:
            return 10.0
        return max(0.01, self.limit_usd - self.spent_usd)

    def record(self, cost_usd: float) -> None:
        self.spent_usd += max(0.0, cost_usd)


class LLMBackend(ABC):
    backend_name: str = "abstract"

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        raise NotImplementedError


class ScriptedBackend(LLMBackend):
    """Deterministic offline backend for tests and dry-runs."""

    backend_name = "scripted"

    def __init__(
        self,
        responder: Callable[[str, str], str],
        model: str = "scripted-deterministic",
    ) -> None:
        super().__init__(model=model, temperature=0.0)
        self._responder = responder

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        t0 = time.monotonic()
        text = self._responder(system_prompt, user_prompt)
        dt = time.monotonic() - t0
        usage = LLMUsage(
            input_tokens=max(1, len(system_prompt + user_prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            cost_usd=0.0,
            duration_seconds=dt,
        )
        return LLMResponse(text=text, model=self.model, usage=usage)


class OpenAICompatBackend(LLMBackend):
    """OpenAI-compatible /v1/chat/completions backend (OpenAI, OpenRouter, vLLM, Ollama)."""

    backend_name = "openai"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__(model=model, temperature=temperature)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        if not self.api_key and "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        text = data["choices"][0]["message"]["content"] or ""
        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("prompt_tokens", 0))
        out_tok = int(raw_usage.get("completion_tokens", 0))
        cached_tok = int((raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        observed = str(data.get("model") or self.model)
        cost = estimate_cost_usd(observed, in_tok, out_tok, cached_tok)
        if budget is not None:
            budget.record(cost)
        return LLMResponse(
            text=text,
            model=observed,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=cost,
                duration_seconds=dt,
            ),
            raw_meta={"id": data.get("id")},
        )


class AnthropicBackend(LLMBackend):
    """Anthropic Messages API backend using stdlib urllib."""

    backend_name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        temperature: float = 0.0,
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__(model=model, temperature=temperature)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("input_tokens", 0))
        out_tok = int(raw_usage.get("output_tokens", 0))
        cached_tok = int(raw_usage.get("cache_read_input_tokens", 0))
        observed = str(data.get("model") or self.model)
        cost = estimate_cost_usd(observed, in_tok, out_tok, cached_tok)
        if budget is not None:
            budget.record(cost)
        return LLMResponse(
            text=text,
            model=observed,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=cost,
                duration_seconds=dt,
            ),
            raw_meta={"id": data.get("id")},
        )


class GeminiBackend(LLMBackend):
    """Google Gemini REST API backend using stdlib urllib."""

    backend_name = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__(model=model, temperature=temperature)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(p.get("text", "") for p in parts)
        meta = data.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount", 0))
        out_tok = int(meta.get("candidatesTokenCount", 0))
        cached_tok = int(meta.get("cachedContentTokenCount", 0))
        cost = estimate_cost_usd(self.model, in_tok, out_tok, cached_tok)
        if budget is not None:
            budget.record(cost)
        return LLMResponse(
            text=text,
            model=self.model,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=cost,
                duration_seconds=dt,
            ),
        )


class ClaudeCLIBackend(LLMBackend):
    """Isolated headless Claude Code CLI backend (`claude -p`).

    Runs inside an empty temporary directory with `--setting-sources ""`,
    `--strict-mcp-config`, `--disable-slash-commands`, and `--tools ""` so no
    personal CLAUDE.md, skills, or MCP servers ever contaminate eval sessions.
    """

    backend_name = "claude-cli"

    def __init__(
        self,
        model: str = "haiku",
        effort: str | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__(model=model, temperature=0.0)
        self.effort = effort
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        per_call_cap = min(0.50, budget.remaining_usd()) if budget is not None else 0.50
        cmd = [
            "claude",
            "-p",
            user_prompt,
            "--model",
            self.model,
            "--output-format",
            "json",
            "--max-budget-usd",
            f"{per_call_cap:.4f}",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--system-prompt",
            system_prompt,
            "--tools",
            "",
        ]
        if self.effort:
            cmd.extend(["--effort", self.effort])

        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="eb_claude_") as tmpdir:
            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        dt = time.monotonic() - t0
        stdout = proc.stdout.strip()
        if not stdout:
            raise RuntimeError(f"claude CLI failed (rc={proc.returncode}): {proc.stderr[:400]}")
        data = json.loads(stdout)
        if data.get("is_error"):
            raise RuntimeError(f"claude CLI error ({data.get('subtype')}): {data.get('errors')}")
        text = str(data.get("result") or "")
        cost = float(data.get("total_cost_usd") or 0.0)
        model_usage = data.get("modelUsage") or {}
        observed = self.model
        in_tok = 0
        out_tok = 0
        cached_tok = 0
        if model_usage:
            first_key = next(iter(model_usage))
            mu = model_usage[first_key]
            observed = str(mu.get("canonicalModel") or first_key)
            in_tok = int(mu.get("inputTokens", 0)) + int(mu.get("cacheCreationInputTokens", 0))
            cached_tok = int(mu.get("cacheReadInputTokens", 0))
            out_tok = int(mu.get("outputTokens", 0))
        if budget is not None:
            budget.record(cost)
        return LLMResponse(
            text=text,
            model=observed,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=cost,
                duration_seconds=dt,
            ),
            raw_meta={"session_id": data.get("session_id"), "subtype": data.get("subtype")},
        )


class CodexCLIBackend(LLMBackend):
    """Isolated headless OpenAI Codex CLI backend (`codex exec --json`).

    Runs inside an empty temporary directory with `--ephemeral`,
    `--ignore-user-config`, `--ignore-rules`, and `--sandbox read-only`.
    """

    backend_name = "codex-cli"

    def __init__(
        self,
        model: str = "default",
        reasoning_effort: str | None = "low",
        timeout_seconds: int = 180,
    ) -> None:
        super().__init__(model=model, temperature=0.0)
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        budget: BudgetTracker | None = None,
        max_tokens: int = 1600,
    ) -> LLMResponse:
        if budget is not None:
            budget.check_before_call()
        combined_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"TASK:\n{user_prompt}\n\n"
            "Do not run shell commands or inspect local files; answer directly from the provided context."
        )
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="eb_codex_") as tmpdir:
            cmd = [
                "codex",
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-C",
                tmpdir,
                "--config",
                'approval_policy="never"',
                "--json",
            ]
            if self.model and self.model != "default":
                cmd.extend(["-m", self.model])
            if self.reasoning_effort:
                cmd.extend(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'])
            cmd.append(combined_prompt)

            proc = subprocess.run(
                cmd,
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        dt = time.monotonic() - t0
        messages: list[str] = []
        in_tok = 0
        cached_tok = 0
        out_tok = 0
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") == "agent_message" and item.get("text"):
                    messages.append(str(item["text"]))
            elif ev.get("type") == "turn.completed":
                u = ev.get("usage") or {}
                in_tok += int(u.get("input_tokens", 0))
                cached_tok += int(u.get("cached_input_tokens", 0))
                out_tok += int(u.get("output_tokens", 0))
        if not messages:
            raise RuntimeError(
                f"codex CLI returned no agent_message (rc={proc.returncode}): {proc.stderr[:400]}"
            )
        text = messages[-1]
        observed = self.model if self.model != "default" else "codex-default"
        # Codex CLI runs on subscription; record estimated equivalent API list cost for transparency.
        cost = estimate_cost_usd(observed, in_tok, out_tok, cached_tok)
        if budget is not None:
            budget.record(cost)
        return LLMResponse(
            text=text,
            model=observed,
            usage=LLMUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=cost,
                duration_seconds=dt,
            ),
            raw_meta={"billing": "subscription_estimated_list_usd"},
        )


def build_backend(
    backend_name: str,
    model: str,
    *,
    base_url: str | None = None,
    effort: str | None = None,
) -> LLMBackend:
    name = backend_name.lower()
    if name == "openai":
        return OpenAICompatBackend(model=model, base_url=base_url)
    if name == "anthropic":
        return AnthropicBackend(model=model)
    if name == "gemini":
        return GeminiBackend(model=model)
    if name == "claude-cli":
        return ClaudeCLIBackend(model=model, effort=effort)
    if name == "codex-cli":
        return CodexCLIBackend(model=model, reasoning_effort=effort or "low")
    raise ValueError(f"Unsupported backend: {backend_name!r}")
