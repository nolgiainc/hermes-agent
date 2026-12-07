"""NOL-2308: a /v1/runs run stops at the credit ceiling the Nolgia relay sends.

Proofs wave two, G14: an Agency poster run carried ``credit_ceiling`` 650 and metered 903 credits
(5,030,581 tokens, $9.03 at the provider) because the pod reported its usage only when the run
ended. These tests pin:

- the meter prices a run as nolgia-api billing does (``credits.AgentTurnCostUSD``);
- the real turn loop stops before the model call (or tool batch) that would pass the line, and the
  turn completes with the stop reply and its usage;
- a run under its line, and a run with no line, are unchanged;
- the stop reply: one plain sentence, or the sentence plus the ``asset:<id>`` lines of what the run
  made;
- ``POST /v1/runs`` wires the line from ``credit_ceiling`` / ``max_cost_usd`` and reports it.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from gateway.platforms import nolgia_run_budget as rb
from gateway.platforms.nolgia_run_budget import (
    STOP_SENTENCE,
    STOP_WITH_ASSETS,
    BrainRate,
    RunBudget,
    brain_rate,
    credits_for_cost,
    made_this_turn,
    parse_run_budget,
    run_cost_usd,
    stop_reply,
)
from agent.spend_guard import SKIPPED_TOOL_RESULT, SPEND_LIMIT_EXIT_REASON, spend_guard_stop

ASSET_A = "11111111-1111-4111-8111-111111111111"
ASSET_B = "22222222-2222-4222-8222-222222222222"
ASSET_IN = "33333333-3333-4333-8333-333333333333"


@pytest.fixture(autouse=True)
def _guard_on(monkeypatch):
    monkeypatch.delenv("NOLGIA_RUN_BUDGET", raising=False)


# ---------------------------------------------------------------------------
# The meter: what billing will say
# ---------------------------------------------------------------------------


def test_cost_matches_nolgia_api_formula_for_opus():
    """claude-opus-5-5 at $4 in / $20 out / $0.20 cache read; cache writes at the input rate."""
    rate = brain_rate("claude-opus-5-5")
    assert rate == BrainRate(4.0, 20.0, 0.20)
    cost = run_cost_usd(rate, input_tokens=1_000_000, output_tokens=10_000,
                        cache_read_tokens=770_000, cache_write_tokens=30_000)
    # uncached 200k x $4 + reads 770k x $0.20 + writes 30k x $4 + out 10k x $20
    assert cost == pytest.approx(0.8 + 0.154 + 0.12 + 0.2)


def test_cache_counts_are_clamped_so_a_bad_report_only_over_counts():
    rate = BrainRate(1.0, 2.0, 0.1)
    assert run_cost_usd(rate, input_tokens=100, output_tokens=0, cache_read_tokens=500) == pytest.approx(100 * 0.1 / 1e6)
    assert run_cost_usd(rate, input_tokens=-5, output_tokens=-1) == 0.0


def test_rates_follow_announced_step_ups_and_bare_ids():
    assert brain_rate("gemini-4-argon", datetime(2026, 11, 30, tzinfo=timezone.utc)) == BrainRate(2.0, 10.0, 0.10)
    assert brain_rate("gemini-4-argon", datetime(2026, 12, 1, tzinfo=timezone.utc)) == BrainRate(4.0, 20.0, 0.20)
    assert brain_rate("anthropic/claude-opus-5-5") == brain_rate("claude-opus-5-5")
    assert brain_rate("deepseek-v4-flash") == BrainRate(0.09, 0.18, 0.018)
    assert brain_rate("no-such-brain") is None


def test_credits_round_like_billing():
    assert credits_for_cost(6.50) == 650  # exactly on the line is not 651
    assert credits_for_cost(6.5000001) == 651
    assert credits_for_cost(0) == 0


# ---------------------------------------------------------------------------
# The request: credit_ceiling / max_cost_usd
# ---------------------------------------------------------------------------


def test_no_ceiling_is_no_budget():
    assert parse_run_budget({"input": "hi"}) == (None, "")
    assert parse_run_budget({"input": "hi", "credit_ceiling": 0}) == (None, "")
    assert parse_run_budget("not a dict") == (None, "")


def test_max_cost_usd_is_the_line_and_ceiling_alone_uses_the_credit_basis():
    budget, err = parse_run_budget({"credit_ceiling": 650, "max_cost_usd": 6.5, "model": "claude-opus-5-5"})
    assert err == "" and budget == RunBudget(line_usd=6.5, credit_ceiling=650, model="claude-opus-5-5")
    budget, err = parse_run_budget({"credit_ceiling": 650})
    assert err == "" and budget is not None
    assert budget.line_usd == pytest.approx(6.5) and budget.model == ""


@pytest.mark.parametrize("body", [
    {"credit_ceiling": -1}, {"credit_ceiling": "650"}, {"credit_ceiling": 6.5}, {"credit_ceiling": True},
    {"max_cost_usd": -0.5}, {"max_cost_usd": "6.5"}, {"max_cost_usd": float("inf")},
])
def test_malformed_line_is_refused(body):
    budget, err = parse_run_budget(body)
    assert budget is None and err


def test_escape_hatch_switches_the_guard_off(monkeypatch):
    monkeypatch.setenv("NOLGIA_RUN_BUDGET", "0")
    assert parse_run_budget({"credit_ceiling": 650, "max_cost_usd": 6.5}) == (None, "")


# ---------------------------------------------------------------------------
# The stop reply
# ---------------------------------------------------------------------------


def test_stop_message_is_one_plain_sentence_without_assets():
    assert stop_reply([]) == STOP_SENTENCE
    assert STOP_SENTENCE.count(".") == 1 and STOP_SENTENCE.endswith(".")
    assert "—" not in STOP_SENTENCE + STOP_WITH_ASSETS  # the persona never writes an em dash
    assert "credit" not in STOP_SENTENCE.lower()  # never quote the limit


def test_stop_message_ends_with_each_asset_on_its_own_line():
    reply = stop_reply([f"asset:{ASSET_A}"])
    assert reply == f"{STOP_WITH_ASSETS}\n\nasset:{ASSET_A}"
    assert reply.splitlines()[-1] == f"asset:{ASSET_A}"


def test_assets_the_agent_named_win_over_tool_output():
    turn = [
        {"role": "tool", "content": f'{{"ok": true}} asset:{ASSET_A}'},
        {"role": "assistant", "content": f"The poster is ready: asset:{ASSET_B.upper()}"},
    ]
    assert made_this_turn(turn) == [f"asset:{ASSET_B}"]


def test_only_the_last_tool_asset_and_never_an_input():
    before = [{"role": "user", "content": f"Make a poster.\n- asset:{ASSET_IN}"}]
    turn = [
        {"role": "tool", "content": f"plate asset:{ASSET_A}"},
        {"role": "tool", "content": f"poster asset:{ASSET_B}"},
        {"role": "tool", "content": f"read the reference asset:{ASSET_IN}"},
    ]
    assert made_this_turn(turn, before) == [f"asset:{ASSET_B}"]
    assert made_this_turn([{"role": "tool", "content": "no files"}]) == []


# ---------------------------------------------------------------------------
# The guard against the agent's own counters
# ---------------------------------------------------------------------------


def _counters(prompt=0, completion=0, cache_read=0, cache_write=0, model="claude-opus-5-5"):
    return SimpleNamespace(model=model, session_prompt_tokens=prompt, session_completion_tokens=completion,
                           session_cache_read_tokens=cache_read, session_cache_write_tokens=cache_write)


def test_guard_estimates_the_next_call_from_the_last_one():
    guard = RunBudget(line_usd=1.0, credit_ceiling=100, model="claude-opus-5-5").guard("run_x")
    agent = _counters()
    messages = [{"role": "user", "content": "go"}]
    assert guard.check(agent, "model_call", messages) is None  # first call: nothing known yet
    agent.session_prompt_tokens = 100_000  # $0.40
    assert guard.check(agent, "model_call", messages) is None  # 0.40 + 0.40 <= 1.00
    agent.session_prompt_tokens = 200_000  # $0.80
    assert guard.check(agent, "model_call", messages) == STOP_SENTENCE  # 0.80 + 0.40 > 1.00
    assert guard.stopped and guard.check(agent, "model_call", messages) == STOP_SENTENCE


def test_guard_lets_a_tool_batch_run_inside_the_line_but_not_past_it():
    messages = []
    agent = _counters()
    guard = RunBudget(line_usd=1.0, model="claude-opus-5-5").guard()
    assert guard.check(agent, "model_call", messages) is None
    agent.session_prompt_tokens = 200_000  # the first call cost $0.80; another would not fit
    # A tool adds no model tokens of its own: it runs while the run is inside its line.
    assert guard.check(agent, "tool_call", messages, ("terminal",)) is None
    # delegate_task starts a child that calls a model: about one more call ($0.80).
    assert guard.check(agent, "tool_call", messages, ("terminal", "delegate_task")) == STOP_SENTENCE

    past = RunBudget(line_usd=1.0, model="claude-opus-5-5").guard()
    assert past.check(_counters(), "model_call", messages) is None
    # A call that cost more than its estimate leaves the run past its line: no tool runs.
    assert past.check(_counters(prompt=300_000), "tool_call", messages, ("terminal",)) == STOP_SENTENCE


def test_unknown_brain_meters_with_the_agents_own_estimate_or_not_at_all():
    guard = RunBudget(line_usd=0.5).guard()
    agent = SimpleNamespace(model="mystery-brain", session_estimated_cost_usd=0.6)
    assert guard.check(agent, "model_call", []) == STOP_SENTENCE
    unpriced = RunBudget(line_usd=0.5).guard()
    assert unpriced.check(SimpleNamespace(model="mystery-brain"), "model_call", []) is None
    assert unpriced.report(SimpleNamespace(model="mystery-brain"))["metered"] is False


def test_the_seam_fails_open_when_a_guard_raises():
    class Broken:
        def check(self, *_a):
            raise RuntimeError("boom")
    assert spend_guard_stop(SimpleNamespace(spend_guard=Broken()), "model_call", []) is None
    assert spend_guard_stop(SimpleNamespace(), "model_call", []) is None


# ---------------------------------------------------------------------------
# The real turn loop (same harness as tests/agent/test_background_review_input_budget.py)
# ---------------------------------------------------------------------------


def _tool_call(call_id: str) -> SimpleNamespace:
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'))


def _tool_response(prompt_tokens: int, call_id: str = "call_1", content=None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, reasoning_content=None, reasoning=None,
                              tool_calls=[_tool_call(call_id)])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], model="test/model",
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=1_000,
                              total_tokens=prompt_tokens + 1_000))


def _final_response() -> SimpleNamespace:
    message = SimpleNamespace(content="done", reasoning_content=None, reasoning=None, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           model="test/model", usage=None)


def _make_loop_agent(tool_outputs=None) -> Any:
    from run_agent import AIAgent

    tool_def = {"type": "function", "function": {
        "name": "web_search", "description": "Search the web",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
    with (
        patch("model_tools.get_tool_definitions", return_value=[tool_def]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.get_model_context_length", return_value=256_000),
        patch("agent.context_compressor.get_model_context_length", return_value=256_000),
    ):
        agent: Any = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        max_iterations=10)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent._disable_streaming = True
    agent.tool_delay = 0
    agent.save_trajectories = False
    agent.max_compression_attempts = 1
    compressor = MagicMock()
    compressor.protect_first_n = 3
    compressor.protect_last_n = 20
    compressor.threshold_tokens = 999_999_999
    compressor.context_length = 1_000_000_000
    compressor.last_prompt_tokens = -1
    compressor._verify_compaction_cleared_threshold = False
    compressor.awaiting_real_usage_after_compression = False
    compressor.should_compress.return_value = False
    compressor.should_compress_info.return_value = (False, None)
    compressor.should_compress_preflight.return_value = False
    compressor.should_defer_preflight_to_real_usage.return_value = False
    compressor.get_active_compression_failure_cooldown.return_value = None
    compressor.select_context.return_value = None
    compressor.get_automatic_compaction_status_message.return_value = ""
    agent.compression_enabled = False
    agent.context_compressor = compressor
    outputs = list(tool_outputs or [])
    ran = []

    def _fake_execute_tool_calls(assistant_message, messages, *_args):
        call = assistant_message.tool_calls[0]
        ran.append(call.id)
        messages.append({"role": "tool", "name": call.function.name, "tool_call_id": call.id,
                         "content": outputs.pop(0) if outputs else "ok"})

    agent._execute_tool_calls = _fake_execute_tool_calls
    return agent, ran


def _run(agent, responses, user_message="make the poster"):
    agent.client.chat.completions.create.side_effect = responses
    with (
        patch.object(agent, "_flush_messages_to_session_db", return_value=True),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(user_message)


def _calls(agent) -> int:
    return agent.client.chat.completions.create.call_count


# Each scripted tool call: 100,000 prompt + 1,000 output tokens on claude-opus-5-5 = $0.42.
_CALL_USD = 100_000 * 4.0 / 1e6 + 1_000 * 20.0 / 1e6


def _opus_budget(credits: int) -> RunBudget:
    return RunBudget(line_usd=credits * rb.CREDIT_BASIS_USD, credit_ceiling=credits, model="claude-opus-5-5")


def test_a_run_with_a_low_ceiling_stops_at_the_ceiling():
    """100 credits = $1.00: two calls fit ($0.84), a third ($0.42 more) would not."""
    agent, _ = _make_loop_agent()
    guard = _opus_budget(100).guard("run_low")
    agent.spend_guard = guard
    result = _run(agent, [_tool_response(100_000, f"call_{i}") for i in range(5)] + [_final_response()])

    assert _calls(agent) == 2
    assert result["completed"] is True and result.get("failed") is not True
    assert result["turn_exit_reason"] == SPEND_LIMIT_EXIT_REASON
    assert result["final_response"] == STOP_SENTENCE
    # The run billed at or under its ceiling, and the usage it reports is the full run.
    spent = guard.spent(agent)
    assert spent == pytest.approx(2 * _CALL_USD)
    assert spent is not None and credits_for_cost(spent) <= 100
    assert agent.session_prompt_tokens == 200_000
    # The transcript closes on the stop reply, after both tool results.
    last = result["messages"][-1]
    assert (last["role"], last["content"]) == ("assistant", STOP_SENTENCE)
    assert [m["role"] for m in result["messages"][-3:]] == ["assistant", "tool", "assistant"]
    assert guard.report(agent) == {"max_cost_usd": 1.0, "spent_usd": pytest.approx(0.84), "metered": True,
                                   "stopped": True, "credit_ceiling": 100}


def test_a_run_under_its_ceiling_is_unchanged():
    agent, _ = _make_loop_agent()
    agent.spend_guard = _opus_budget(1_000).guard()
    result = _run(agent, [_tool_response(100_000, f"call_{i}") for i in range(3)] + [_final_response()])
    assert _calls(agent) == 4
    assert result["completed"] is True
    assert result["final_response"] == "done"
    assert agent.spend_guard.stopped is False


def test_a_run_with_no_ceiling_is_unchanged():
    agent, _ = _make_loop_agent()
    result = _run(agent, [_tool_response(100_000, f"call_{i}") for i in range(3)] + [_final_response()])
    assert _calls(agent) == 4
    assert result["completed"] is True
    assert result["final_response"] == "done"
    assert result["turn_exit_reason"] != SPEND_LIMIT_EXIT_REASON


def test_a_call_that_overshoots_stops_before_its_tools_run():
    """30 credits = $0.30 and the first call alone costs $0.42: its tool batch never runs, gets a
    skipped result each, and no second call is made."""
    agent, ran = _make_loop_agent()
    agent.spend_guard = _opus_budget(30).guard()
    result = _run(agent, [_tool_response(100_000, "call_a"), _final_response()])
    assert _calls(agent) == 1
    assert ran == []
    tool_rows = [m for m in result["messages"] if m.get("role") == "tool"]
    assert len(tool_rows) == 1 and tool_rows[0]["tool_call_id"] == "call_a"
    assert SKIPPED_TOOL_RESULT.format(name="web_search") in tool_rows[0]["content"]
    assert result["final_response"] == STOP_SENTENCE and result["completed"] is True


def test_the_stop_delivers_what_the_run_made():
    agent, _ = _make_loop_agent(tool_outputs=[f"plate asset:{ASSET_A}", f"poster asset:{ASSET_B}"])
    agent.spend_guard = _opus_budget(100).guard()
    result = _run(agent, [_tool_response(100_000, f"call_{i}") for i in range(5)] + [_final_response()],
                  user_message=f"Make a poster from my photo.\n- asset:{ASSET_IN}")
    assert _calls(agent) == 2
    assert result["final_response"] == f"{STOP_WITH_ASSETS}\n\nasset:{ASSET_B}"


# ---------------------------------------------------------------------------
# POST /v1/runs
# ---------------------------------------------------------------------------


async def _post_and_settle(cli, body):
    resp = await cli.post("/v1/runs", json=body)
    payload = await resp.json()
    if resp.status != 202:
        return resp.status, payload
    run_id = payload["run_id"]
    for _ in range(60):
        status = await (await cli.get(f"/v1/runs/{run_id}")).json()
        if status["status"] in ("completed", "failed", "cancelled"):
            return resp.status, status
        await asyncio.sleep(0.05)
    raise AssertionError("run did not settle")


def _runs_app():
    from aiohttp import web

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    return adapter, app


def _scripted_agent(seen):
    """A stand-in agent whose run asks its guard like the real loop: before each of three calls."""
    from agent.spend_guard import spend_guard_stop as stop

    agent = MagicMock()
    agent.model = "claude-opus-5-5"
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0
    agent.session_cache_read_tokens = agent.session_cache_write_tokens = 0

    def run_conversation(**_kwargs):
        seen["guard"] = agent.__dict__.get("spend_guard")
        for _ in range(3):
            reply = stop(agent, "model_call", []) if seen["guard"] is not None else None
            if reply is not None:
                return {"final_response": reply, "completed": True, "turn_exit_reason": SPEND_LIMIT_EXIT_REASON}
            agent.session_prompt_tokens += 100_000
            agent.session_total_tokens += 100_000
        return {"final_response": "done", "completed": True}

    agent.run_conversation.side_effect = run_conversation
    return agent


@pytest.mark.asyncio
async def test_runs_endpoint_wires_the_ceiling_and_reports_it():
    from aiohttp.test_utils import TestClient, TestServer

    adapter, app = _runs_app()
    seen = {}
    async with TestClient(TestServer(app)) as cli:
        with patch.object(adapter, "_create_agent", return_value=_scripted_agent(seen)):
            code, status = await _post_and_settle(
                cli, {"input": "make the poster", "model": "claude-opus-5-5", "credit_ceiling": 70, "max_cost_usd": 0.7})
    assert code == 202
    assert isinstance(seen["guard"], rb.RunBudgetGuard)
    assert seen["guard"].budget == RunBudget(line_usd=0.7, credit_ceiling=70, model="claude-opus-5-5")
    # $0.40 after one call; the second would make $0.80 > $0.70.
    assert status["status"] == "completed"
    assert status["output"] == STOP_SENTENCE
    assert status["usage"]["input_tokens"] == 100_000
    assert status["budget"] == {"max_cost_usd": 0.7, "spent_usd": 0.4, "metered": True, "stopped": True,
                                "credit_ceiling": 70}


@pytest.mark.asyncio
async def test_runs_endpoint_without_a_ceiling_is_unchanged():
    from aiohttp.test_utils import TestClient, TestServer

    adapter, app = _runs_app()
    seen = {}
    async with TestClient(TestServer(app)) as cli:
        with patch.object(adapter, "_create_agent", return_value=_scripted_agent(seen)):
            code, status = await _post_and_settle(cli, {"input": "make the poster", "model": "claude-opus-5-5"})
    assert code == 202
    assert seen["guard"] is None
    assert status["status"] == "completed" and status["output"] == "done"
    assert "budget" not in status


@pytest.mark.asyncio
async def test_runs_endpoint_refuses_a_malformed_ceiling():
    from aiohttp.test_utils import TestClient, TestServer

    adapter, app = _runs_app()
    async with TestClient(TestServer(app)) as cli:
        with patch.object(adapter, "_create_agent") as create:
            code, payload = await _post_and_settle(cli, {"input": "hi", "credit_ceiling": "lots"})
    assert code == 400
    assert "credit_ceiling" in payload["error"]["message"]
    create.assert_not_called()
