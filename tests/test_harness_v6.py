"""The v6 TD harness (fugal_subnet/tee/harness_v6.py): messages and tools sent as they are,
the answer cap, tool-call answers graded and hashed, costs in integer picodollars. Fake
upstreams on loopback; no provider is called."""
import json

import pytest

from fugal_subnet import graders_v6
from fugal_subnet.tee import harness_v6 as h6
from fugal_subnet.tee import runtime
from tests.test_v6_failover import Upstream


def row(messages, tools, grader, family="tool"):
    r = {"family": family, "source": "generated", "messages": messages, "tools": tools,
         "grader": grader}
    r["qid"] = h6.qid_of(r)
    r["in_tokens"] = 123
    return r


TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
Q_TOOL = row(
    [{"role": "system", "content": "You are a coding agent."},
     {"role": "user", "content": "Open the config."},
     {"role": "assistant", "content": None, "tool_calls": [
         {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "see conf/app.yaml"},
     {"role": "user", "content": "Go on."}],
    TOOLS,
    {"kind": "tool_call", "order": "exact", "allow_extra": False,
     "expect": [{"name": "read_file", "arguments": {"path": "conf/app.yaml"}, "match": {"path": "normalized"}}]})
Q_CHAT = row([{"role": "user", "content": "Reply with one word."}], [],
             {"kind": "constraints", "checks": [{"type": "max_words", "n": 1}]}, family="chat")
PRICES = {"openai/gpt-x@high": h6.Price(price_in=2_000_000, price_out=8_000_000),
          "acme/small@low": h6.Price(price_in=100_000, price_out=400_000)}


def tool_reply(n):
    return 200, {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "z", "type": "function", "function": {"name": "read_file",
                                                     "arguments": '{"path": "./conf/app.yaml"}'}}]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}, 0


def test_entry_ids_and_cap():
    assert h6.parse_entry("openai/gpt-x@high") == ("openai/gpt-x", "high")
    for bad in ("openai/gpt-x", "gpt@high", "openai/gpt-x@none", "openai/gpt-x@", 5, "a/b@high@low"):
        with pytest.raises(ValueError):
            h6.parse_entry(bad)
    assert h6.ANSWER_CAP == 32_000 and not hasattr(h6, "answer_cap")


def test_request_body_sends_messages_and_tools_only():
    body = h6.request_body(Q_TOOL, "openai/gpt-x@high")
    assert body == {"model": "openai/gpt-x", "messages": Q_TOOL["messages"], "tools": TOOLS,
                    "max_tokens": 32_000, "reasoning": {"effort": "high"}}
    assert "grader" not in json.dumps(body)
    chat = h6.request_body(Q_CHAT, "acme/small@low")
    assert "tools" not in chat and chat["max_tokens"] == 32_000


def test_check_question_refuses_a_changed_row():
    h6.check_question(Q_TOOL)
    changed = json.loads(json.dumps(Q_TOOL))
    changed["messages"][-1]["content"] = "Delete everything."
    with pytest.raises(h6.QuestionRefused, match="qid"):
        h6.check_question(changed)
    for bad in ({**Q_CHAT, "messages": []}, {**Q_CHAT, "tools": None},
                {**Q_CHAT, "grader": {"kind": "llm_judge"}},
                {**Q_CHAT, "messages": [{"role": "assistant", "content": "x"}]}):
        with pytest.raises(h6.QuestionRefused):
            h6.check_question(bad)


def test_qid_ignores_in_tokens_only():
    a = dict(Q_CHAT, in_tokens=1)
    assert h6.qid_of(a) == Q_CHAT["qid"]
    assert h6.qid_of(dict(Q_CHAT, source="public:x")) != Q_CHAT["qid"]


@pytest.fixture
def fake(monkeypatch):
    made = []

    def make(gw, orr):
        g, o = Upstream(gw), Upstream(orr)
        made.extend([g, o])
        monkeypatch.setattr(runtime, "GATEWAY_BASE", g.base)
        monkeypatch.setattr(runtime, "_OPENROUTER_BASE", o.base)
        monkeypatch.setattr(runtime, "_retry_wait", lambda a, r: 0.0)
        return g, o
    yield make
    for u in made:
        u.close()


def test_run_cells_end_to_end(fake):
    def chat(n):
        return 200, {"choices": [{"message": {"content": "Sure."}}],
                     "usage": {"prompt_tokens": 20, "completion_tokens": 2}}, 0
    g, o = fake(lambda n: (402, {}, 0), lambda n: tool_reply(n) if n == 0 else chat(n))
    rt, proxy = h6.start_proxy("or-key", "gw-key", PRICES)
    answers = {}
    try:
        res = h6.run_cells(proxy, [(Q_TOOL, "openai/gpt-x@high")], 7, PRICES, concurrency=1,
                           answers=answers)
        res += h6.run_cells(proxy, [(Q_CHAT, "acme/small@low")], 7, PRICES, concurrency=1)
    finally:
        rt.teardown()
    tool, chat_r = res
    assert tool.y == 1 and not tool.failed and tool.upstream == "openrouter"
    assert tool.prompt_tokens == 1000 and tool.completion_tokens == 50
    assert tool.cost_pd == 1000 * 2_000_000 + 50 * 8_000_000
    ans = answers[f"7:{Q_TOOL['qid']}:openai/gpt-x@high"]
    assert ans == {"content": "", "tool_calls": [{"name": "read_file", "arguments": {"path": "./conf/app.yaml"}}]}
    assert tool.answer_sha256 == graders_v6.answer_sha256(ans)
    assert chat_r.y == 1 and chat_r.cost_pd == 20 * 100_000 + 2 * 400_000
    sent = json.loads(o.calls[0]["body"])
    assert sent["tools"] == TOOLS and sent["max_tokens"] == 32_000
    assert sent["messages"] == Q_TOOL["messages"]
    assert len(h6.results_sha256(res)) == 64


def test_vote_costs_only_the_graded_completion(fake):
    # The gateway bills a completion with no answer; OpenRouter's first try bills another
    # with no answer; its retry answers. Only the answered completion is the vote's cost.
    def unanswered(pt):
        return 200, {"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": 7}}, 0
    g, o = fake(lambda n: unanswered(900), lambda n: unanswered(800) if n == 0 else tool_reply(n))
    rt, proxy = h6.start_proxy("or-key", "gw-key", PRICES)
    try:
        (r,) = h6.run_cells(proxy, [(Q_TOOL, "openai/gpt-x@high")], 3, PRICES, concurrency=1)
    finally:
        rt.teardown()
    rid = f"3:{Q_TOOL['qid']}:openai/gpt-x@high"
    assert len([x for x in proxy.records if x.request_id == rid]) == 3
    assert r.y == 1 and r.upstream == "openrouter"
    assert (r.prompt_tokens, r.completion_tokens) == (1000, 50)
    assert r.cost_pd == 1000 * 2_000_000 + 50 * 8_000_000


def test_answer_the_proxy_did_not_meter_is_no_vote(fake, monkeypatch):
    fake(lambda n: tool_reply(n), lambda n: (500, {}, 0))
    rt, proxy = h6.start_proxy("or-key", "gw-key", PRICES)
    monkeypatch.setattr(h6, "graded_record", lambda records, rid, sha: None)
    try:
        (r,) = h6.run_cells(proxy, [(Q_TOOL, "openai/gpt-x@high")], 3, PRICES, concurrency=1)
    finally:
        rt.teardown()
    assert r.failed and r.y == 0 and r.cost_pd == 0 and r.upstream == ""


def test_failed_call_is_no_vote(fake):
    fake(lambda n: (500, {}, 0), lambda n: (401, {}, 0))
    rt, proxy = h6.start_proxy("or-key", "gw-key", PRICES)
    try:
        (r,) = h6.run_cells(proxy, [(Q_CHAT, "acme/small@low")], 1, PRICES)
    finally:
        rt.teardown()
    assert r.failed and r.y == 0 and r.answer_sha256 == "" and r.cost_pd == 0


def test_an_unpriced_entry_or_bad_row_is_a_failed_cell_without_a_call(fake):
    """A refused cell is no vote; it never stops the other cells of the epoch."""
    g, o = fake(lambda n: (200, {}, 0), lambda n: (200, {}, 0))
    rt, proxy = h6.start_proxy("or-key", "gw-key", PRICES)
    try:
        got = h6.run_cells(proxy, [(Q_CHAT, "acme/other@low"),
                                   ({**Q_CHAT, "qid": "0" * 64}, "acme/small@low"),
                                   (Q_CHAT, "not an entry")], 1, PRICES)
    finally:
        rt.teardown()
    assert not g.calls and not o.calls
    assert [r.failed for r in got] == [True, True, True]
    assert all(r.cost_pd == 0 and r.y == 0 for r in got)


def test_results_hash_depends_on_every_field():
    base = h6.CellResult("q", "a/b@low", False, 1, "h", 1, 2, 3, "gateway", 5)
    import dataclasses
    other = dataclasses.replace(base, y=0)
    assert h6.results_sha256([base]) != h6.results_sha256([other])
    assert h6.results_sha256([base, other]) != h6.results_sha256([other, base])
