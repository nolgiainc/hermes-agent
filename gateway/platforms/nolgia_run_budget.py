"""Nolgia run budget (NOL-2308): stop a ``/v1/runs`` run at the credit ceiling the platform sent.

WHY. A guided preset run (and every NOLGIA Agency Agent ad) carries the price the customer
approved, ``credit_ceiling``. The platform refuses a generation that would pass it (nolgia-api
``402 approval_required``) and clips the final charge at it, but the agent's OWN model use was
reported only when the run ended, so nothing stopped it: an Agency poster run with a 650-credit
ceiling metered 903 (5,030,581 tokens in 16 minutes, $9.03 at the provider; proofs wave two, G14).
Billing protected the customer; nothing protected the provider cost.

WHAT THE PLATFORM SENDS. Since nolgia-api #1955 the relay's ``POST /v1/runs`` body carries
``credit_ceiling`` (credits) and ``max_cost_usd`` (the same line in provider dollars: one credit
per ``credits.AgentTurnCostBasisUSD`` = $0.01). Both are absent on a turn with no approved price,
and such a run is untouched.

HOW IT METERS. Exactly as billing will: nolgia-api ``credits.AgentTurnCostUSD`` prices the run's
reported usage (the agent's session counters, the same ones ``_run_usage`` reports) at the run's
brain's provider rates, input split into uncached, cache reads and cache writes. ``_BRAIN_RATES``
mirrors nolgia-api's ``agentTurnBrainCOGS`` (internal/credits/agent_turn_pricing.go) and its dated
step-ups; the brain is the one the run was submitted on (``model`` in the body, else the pod's
default), which is the brain billing prices the turn at even after a provider fallback. What
billing does not meter (child subagents' tokens, auxiliary passes) is not metered here either.

WHERE IT STOPS. ``agent.spend_guard`` (agent/spend_guard.py) asks :meth:`RunBudgetGuard.check`
before every model call and before every batch of tool calls. It stops when the run so far plus a
fair estimate of the next step would pass the line:

- a model call is estimated at what the latest call cost (or the run's mean call, if higher):
  each call re-sends the context the last one read, plus what was added since. The first call is
  always allowed: nothing is known yet, and the turn's flat rate, which never exceeds its ceiling,
  is priced for one call.
- a tool call adds no model tokens of its own, so a batch runs while the run is inside its line
  and its results are delivered by the stop reply; ``delegate_task`` starts a child that calls a
  model, so it is estimated as one more call.

HOW IT STOPS. Cleanly: the turn completes with a reply that says, in one plain sentence, that it
stopped at its budget, followed by the asset lines of what the run made (the files the agent itself
named as results in its own text this turn, else the last ``asset:<id>`` a tool reported). The
usage report reaches the platform as on every completed run, and the terminal status carries a
``budget`` object (line, spent, stopped) for the record. ``NOLGIA_RUN_BUDGET=0`` turns the guard
off (the run then behaves as before this change; billing still clips the charge).

Stdlib only, like the other ``nolgia_*`` modules.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# nolgia-api credits.AgentTurnCostBasisUSD: the provider dollars one credit represents.
CREDIT_BASIS_USD = 0.01

STOP_SENTENCE = "I stopped here because this request reached its budget, so the work is not finished."
STOP_WITH_ASSETS = "I stopped here because this request reached its budget. Here is what I made:"


@dataclass(frozen=True)
class BrainRate:
    """A brain's provider price in dollars per million tokens (nolgia-api ``agentBrainCost``).
    A zero cache rate means "no cache price known": that token is priced at the input rate."""

    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0


# Mirror of nolgia-api ``agentTurnBrainCOGS`` (internal/credits/agent_turn_pricing.go, origin/main
# 64c57797, 2026-12-07). Change both together: the pod must stop where billing will say the line is.
_BRAIN_RATES: Dict[str, BrainRate] = {
    "deepseek-v4-flash": BrainRate(0.09, 0.18, 0.018),
    "glm-5.2": BrainRate(0.6286, 1.9756),
    "kimi-k3": BrainRate(3.0, 15.0, 0.30),
    "gemini-3.8-flash": BrainRate(0.75, 3.75, 0.075),
    "gpt-6-astra": BrainRate(10.0, 50.0, 1.0, 12.5),
    "gpt-6.1-sol": BrainRate(2.0, 10.0, 0.10, 2.5),
    "gemini-4-argon": BrainRate(2.0, 10.0, 0.10),
    "claude-opus-5-5": BrainRate(4.0, 20.0, 0.20),
    "claude-sonnet-5-5": BrainRate(2.0, 10.0, 0.20, 2.5),
    "glm-5.3": BrainRate(1.4, 4.4, 0.26),
}

# Mirror of nolgia-api ``agentTurnBrainCOGSChanges``: announced list-price changes, in date order.
_BRAIN_RATE_CHANGES: Dict[str, Tuple[Tuple[datetime, BrainRate], ...]] = {
    "gemini-4-argon": ((datetime(2026, 12, 1, tzinfo=timezone.utc), BrainRate(4.0, 20.0, 0.20)),),
}

_ASSET_RE = re.compile(
    r"asset:([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})")


def run_budget_enabled() -> bool:
    """``NOLGIA_RUN_BUDGET=0`` is the escape hatch; anything else keeps the guard on."""
    return os.environ.get("NOLGIA_RUN_BUDGET", "").strip() != "0"


def brain_rate(model: str, at: Optional[datetime] = None) -> Optional[BrainRate]:
    """The brain's rate in force at ``at`` (now by default), or ``None`` for a brain billing
    does not meter. A provider-prefixed id (``anthropic/claude-opus-5-5``) prices as its bare id."""
    name = (model or "").strip()
    key = name if name in _BRAIN_RATES else name.rsplit("/", 1)[-1].lower()
    rate = _BRAIN_RATES.get(key)
    if rate is None:
        return None
    when = at or datetime.now(timezone.utc)
    for start, changed in _BRAIN_RATE_CHANGES.get(key, ()):
        if when >= start:
            rate = changed
    return rate


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return 0
    return int(value)


def run_cost_usd(rate: BrainRate, *, input_tokens: int, output_tokens: int,
                 cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    """nolgia-api ``agentBrainCost.usd``: ``input_tokens`` is the FULL prompt count; cache reads
    and writes are parts of it, clamped to it, so a malformed report only ever over-counts."""
    prompt, output = _count(input_tokens), _count(output_tokens)
    read = min(_count(cache_read_tokens), prompt)
    write = min(_count(cache_write_tokens), prompt - read)
    uncached = prompt - read - write
    read_rate = rate.cache_read if rate.cache_read > 0 else rate.input
    write_rate = rate.cache_write if rate.cache_write > 0 else rate.input
    return (uncached * rate.input + read * read_rate + write * write_rate + output * rate.output) / 1e6


def credits_for_cost(cost_usd: float) -> int:
    """Credits billing meters for a cost (nolgia-api ``AgentTurnCreditsForCost`` before its floor)."""
    return int(math.ceil(cost_usd / CREDIT_BASIS_USD - 1e-9)) if cost_usd > 0 else 0


@dataclass(frozen=True)
class RunBudget:
    """One run's line, parsed from its ``POST /v1/runs`` body."""

    line_usd: float
    credit_ceiling: Optional[int] = None
    model: str = ""

    def guard(self, run_id: str = "") -> "RunBudgetGuard":
        return RunBudgetGuard(self, run_id=run_id)


def _positive_number(body: Dict[str, Any], key: str, *, whole: bool) -> Tuple[Optional[float], str]:
    raw = body.get(key)
    if raw is None:
        return None, ""
    kind = "a whole number of credits" if whole else "a positive number of dollars"
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        return None, f"'{key}' must be {kind}"
    if whole and raw != int(raw):
        return None, f"'{key}' must be {kind}"
    return (float(raw) if raw > 0 else None), ""


def parse_run_budget(body: Any) -> Tuple[Optional[RunBudget], str]:
    """``(budget, error)`` from a ``/v1/runs`` body. ``max_cost_usd`` is the line when sent; else
    ``credit_ceiling`` at $0.01 a credit. Neither (or zero, or the guard switched off) is no budget:
    the run is exactly as before. A malformed value is a 400, never a silently unguarded run."""
    if not isinstance(body, dict):
        return None, ""
    ceiling, error = _positive_number(body, "credit_ceiling", whole=True)
    if error:
        return None, error
    max_cost, error = _positive_number(body, "max_cost_usd", whole=False)
    if error:
        return None, error
    if max_cost is not None:
        line = max_cost
    elif ceiling is not None:
        line = ceiling * CREDIT_BASIS_USD
    else:
        return None, ""
    if not run_budget_enabled():
        return None, ""
    model = body.get("model") if isinstance(body.get("model"), str) else ""
    return RunBudget(line_usd=line, credit_ceiling=int(ceiling) if ceiling is not None else None,
                     model=model.strip()), ""


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str))
    return ""


def _media_tags(text: str) -> List[str]:
    try:
        from gateway.platforms.base import MEDIA_TAG_CLEANUP_RE
    except Exception:
        return []
    return [f"MEDIA:{m.group('path')}" for m in MEDIA_TAG_CLEANUP_RE.finditer(text)]


def _asset_lines(text: str) -> List[str]:
    return [f"asset:{m.lower()}" for m in _ASSET_RE.findall(text)]


def made_this_turn(messages: Sequence[Any], before: Sequence[Any] = ()) -> List[str]:
    """The reply lines for what the run made, from the turn's own ``messages``: every
    ``asset:<id>`` and ``MEDIA:`` file the agent named in its own text (its choice of result), else
    the last ``asset:<id>`` a tool reported (one: an earlier one may be a plate made on the way).
    An asset already in the messages ``before`` the turn (the brief's attachments, earlier
    replies) is an input, never something this run made."""
    inputs = {line for msg in before if isinstance(msg, dict) for line in _asset_lines(_text_of(msg.get("content")))}
    named: List[str] = []
    from_tools: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        text = _text_of(msg.get("content"))
        if not text:
            continue
        if msg.get("role") == "assistant":
            named.extend(line for line in _asset_lines(text) if line not in inputs)
            named.extend(_media_tags(text))
        elif msg.get("role") == "tool":
            from_tools.extend(line for line in _asset_lines(text) if line not in inputs)
    lines = named or from_tools[-1:]
    return list(dict.fromkeys(lines))


def stop_reply(lines: Sequence[str]) -> str:
    """The stop's final reply: one plain sentence, then each made file on a line of its own (the
    Agency doctrine: the reply ends with ``asset:<id>``; a ``MEDIA:`` file is uploaded on egress)."""
    if not lines:
        return STOP_SENTENCE
    return STOP_WITH_ASSETS + "\n\n" + "\n".join(lines)


@dataclass
class RunBudgetGuard:
    """``agent.spend_guard`` for one run (see agent/spend_guard.py and the module docstring)."""

    budget: RunBudget
    run_id: str = ""
    stopped: bool = False
    reply: str = ""
    _model: Optional[str] = None
    _turn_start: Optional[int] = None
    _spent_seen: Optional[float] = None
    _call_costs: List[float] = field(default_factory=list)

    def _rate(self, agent: Any) -> Optional[BrainRate]:
        if self._model is None:
            self._model = self.budget.model or str(getattr(agent, "model", "") or "")
            if brain_rate(self._model) is None:
                logger.warning(
                    "[nolgia_run_budget] run %s: no rate for brain %r; metering with the agent's own "
                    "cost estimate", self.run_id, self._model)
        return brain_rate(self._model)

    def spent(self, agent: Any) -> Optional[float]:
        """What the run has cost so far, as billing will price it; ``None`` if it cannot be known."""
        rate = self._rate(agent)
        if rate is not None:
            return run_cost_usd(
                rate,
                input_tokens=getattr(agent, "session_prompt_tokens", 0),
                output_tokens=getattr(agent, "session_completion_tokens", 0),
                cache_read_tokens=getattr(agent, "session_cache_read_tokens", 0),
                cache_write_tokens=getattr(agent, "session_cache_write_tokens", 0))
        # A brain billing has no rate for: the agent's own estimate, once it has priced a call (zero
        # means its price map does not know the route either, and nothing is metered).
        own = getattr(agent, "session_estimated_cost_usd", None)
        if isinstance(own, (int, float)) and not isinstance(own, bool) and math.isfinite(own) and own > 0:
            return float(own)
        return None

    def next_call_estimate(self) -> float:
        if not self._call_costs:
            return 0.0
        return max(self._call_costs[-1], sum(self._call_costs) / len(self._call_costs))

    def check(self, agent: Any, stage: str, messages: Any, tool_names: Sequence[str] = ()) -> Optional[str]:
        if self.stopped:
            return self.reply
        if self._turn_start is None and isinstance(messages, list):
            self._turn_start = len(messages)
        spent = self.spent(agent)
        if spent is None:
            return None
        # Only model calls move the counters, so what they rose by since the last check is what
        # the model call(s) in between cost: recorded by whichever check sees it first.
        if self._spent_seen is not None and spent - self._spent_seen > 1e-12:
            self._call_costs.append(spent - self._spent_seen)
        self._spent_seen = spent
        if stage == "model_call" or "delegate_task" in tool_names:
            estimate = self.next_call_estimate()
        else:
            estimate = 0.0
        if spent + estimate <= self.budget.line_usd + 1e-12:
            return None
        self.stopped = True
        self.reply = stop_reply(made_this_turn(*self._split_turn(messages)))
        logger.info(
            "[nolgia_run_budget] run %s stopped before a %s: spent $%.4f + next step $%.4f > line $%.4f "
            "(credit_ceiling=%s, brain=%s, calls metered=%d)", self.run_id, stage, spent, estimate,
            self.budget.line_usd, self.budget.credit_ceiling, self._model, len(self._call_costs))
        return self.reply

    def _split_turn(self, messages: Any) -> Tuple[List[Any], List[Any]]:
        """``(this turn's messages, the ones before it)``, split where the first check saw the list."""
        if not isinstance(messages, list):
            return [], []
        start = self._turn_start or 0
        # A mid-turn compaction can shorten the list below where the turn began; the relay's
        # history is user/assistant text only, so the tool rows are still this run's.
        if start > len(messages):
            def is_tool(m: Any) -> bool:
                return isinstance(m, dict) and m.get("role") == "tool"
            return [m for m in messages if is_tool(m)], [m for m in messages if not is_tool(m)]
        return list(messages[start:]), list(messages[:start])

    def report(self, agent: Any) -> Dict[str, Any]:
        """The ``budget`` object on the run's terminal status."""
        spent = self.spent(agent)
        report: Dict[str, Any] = {
            "max_cost_usd": round(self.budget.line_usd, 6),
            "spent_usd": round(spent, 6) if spent is not None else None,
            "metered": spent is not None,
            "stopped": self.stopped,
        }
        if self.budget.credit_ceiling is not None:
            report["credit_ceiling"] = self.budget.credit_ceiling
        return report
