"""Run spend guard: the seam a surface uses to stop a turn at a cost line.

nolgiainc fork (NOL-2308). ``agent.spend_guard`` is unset on every agent upstream builds, and
then nothing here runs: the loop is exactly as before. A surface that prices its runs (the Nolgia
``/v1/runs`` relay, ``gateway/platforms/nolgia_run_budget.py``) sets an object with

    check(agent, stage, messages, tool_names) -> Optional[str]

which the loop asks before every model call (``stage="model_call"``) and before every batch of
tool calls (``stage="tool_call"``, ``tool_names`` the calls about to run). ``None`` lets the step
run. A non-empty string ends the turn before the step: it becomes the turn's final reply, the
exit reason is :data:`SPEND_LIMIT_EXIT_REASON`, and the turn completes normally (its usage is
reported as usual). Skipped tool calls still get one result each, so the transcript stays paired.

A guard that raises is logged and ignored (fail open): the step runs, as it would with no guard.
All policy (the line, the prices, the reply's words) lives in the guard, never here.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

logger = logging.getLogger("agent.conversation_loop")

SPEND_LIMIT_EXIT_REASON = "spend_limit_reached"
SKIPPED_TOOL_RESULT = "[Tool not run: this run reached its budget, so {name} was skipped]"


def spend_guard_stop(agent: Any, stage: str, messages: Any, tool_names: Sequence[str] = ()) -> Optional[str]:
    """The guard's stop reply for the step about to run, or ``None`` to run it."""
    guard = getattr(agent, "spend_guard", None)
    check = getattr(guard, "check", None) if guard is not None else None
    if not callable(check):
        return None
    try:
        verdict = check(agent, stage, messages, tuple(tool_names))
    except Exception:
        logger.warning("spend guard raised at %s; the step runs unguarded", stage, exc_info=True)
        return None
    if isinstance(verdict, str) and verdict.strip():
        return verdict
    return None


def emit_spend_stop(agent: Any, final_response: str) -> None:
    """Show the stop reply on the live stream, like a guardrail halt, so no client sees a silent end."""
    callback = getattr(agent, "stream_delta_callback", None)
    if not callback:
        return
    try:
        callback(final_response)
        callback(None)
    except Exception:
        logger.debug("spend stop stream emit failed", exc_info=True)
