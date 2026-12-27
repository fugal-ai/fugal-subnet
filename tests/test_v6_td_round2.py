"""Protocol v6 TD fixes from the second review (miner side): one metered proxy per epoch's
cells, priced on that epoch's menu; the gateway breaker and the call records start fresh each
epoch; the day-0 path tears its proxy down; grading runs as answers arrive, in worker
processes with a time limit per cell and one deadline per run. Fake upstreams on loopback; no
provider is called."""
import socket
import time

import pytest

from fugal_subnet.tee import grade_worker as GW
from fugal_subnet.tee import harness_v6 as h6
from fugal_subnet.tee import runtime
from tests.test_harness_v6 import PRICES, Q_CHAT, row
from tests.test_v6_failover import Upstream

E1, E2 = "acme/small@low", "openai/gpt-x@high"


def chat(n):
    return 200, {"choices": [{"message": {"content": "Sure."}}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 2}}, 0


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


def _closed_base():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}/v1"


def test_an_entry_admitted_in_epoch_two_is_priced_and_counted(fake):
    """#1: the proxy is priced on each epoch's menu: a cell of a newly admitted entry is a
    vote, not a paid call dropped as unpriced."""
    fake(lambda n: (402, {}, 0), chat)
    one = {E1: PRICES[E1]}
    (r1,) = h6.run_epoch_cells([(Q_CHAT, E1)], 1, one, openrouter_key="k", gateway_key="g")
    got = h6.run_epoch_cells([(Q_CHAT, E1), (Q_CHAT, E2)], 2, PRICES, openrouter_key="k",
                             gateway_key="g")
    assert not r1.failed and [r.failed for r in got] == [False, False]
    assert got[1].cost_pd == 20 * PRICES[E2].price_in + 2 * PRICES[E2].price_out


def test_run_cells_prices_entries_the_proxy_was_not_started_with(fake):
    """#1 at the lower level: a proxy started on an older menu still prices this epoch's."""
    fake(lambda n: (402, {}, 0), chat)
    rt, proxy = h6.start_proxy("k", "g", {E1: PRICES[E1]})
    try:
        got = h6.run_cells(proxy, [(Q_CHAT, E2)], 2, PRICES, concurrency=1)
    finally:
        rt.teardown()
    assert not got[0].failed and got[0].y == 1


def test_each_epoch_has_a_fresh_proxy_breaker_and_records(fake, monkeypatch):
    """#1: the gateway breaker recovers at the next epoch, and call records do not carry
    over (each run's proxy is torn down after it)."""
    g, o = fake(chat, chat)
    proxies = []
    real = h6.start_proxy

    def spy(*a, **kw):
        rt, p = real(*a, **kw)
        proxies.append((rt, p))
        return rt, p
    monkeypatch.setattr(h6, "start_proxy", spy)
    monkeypatch.setattr(runtime, "GATEWAY_BASE", _closed_base())     # the gateway is down
    n = runtime.GATEWAY_BREAKER_FAILURES
    items = [(row([{"role": "user", "content": f"Reply with one word, {i}."}], [],
                  Q_CHAT["grader"], family="chat"), E1) for i in range(n + 2)]
    got = h6.run_epoch_cells(items, 1, PRICES, openrouter_key="k", gateway_key="g",
                             concurrency=1)
    assert all(not r.failed and r.upstream == "openrouter" for r in got)
    assert proxies[0][1].gateway_breaker.open
    assert proxies[0][1]._server is None                      # torn down
    monkeypatch.setattr(runtime, "GATEWAY_BASE", g.base)      # the gateway is back
    (r,) = h6.run_epoch_cells([(Q_CHAT, E1)], 2, PRICES, openrouter_key="k", gateway_key="g")
    assert r.upstream == "gateway" and len(g.calls) == 1
    second = proxies[1][1]
    assert not second.gateway_breaker.open
    assert [x.request_id.split(":")[0] for x in second.records] == ["2"]


def test_day0_call_uses_a_proxy_of_its_own_and_tears_it_down(fake, monkeypatch):
    """#2: the real day-0 call returns its cells (no AttributeError after the calls were
    paid for), with fewer calls in flight than an epoch."""
    from neurons import miner
    fake(lambda n: (402, {}, 0), chat)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("FUGAL_API_KEY", "g")
    seen = {}
    real = h6.run_epoch_cells

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)
    monkeypatch.setattr(h6, "run_epoch_cells", spy)
    got = miner._v6_day0_call([(Q_CHAT, E1)], PRICES)
    assert len(got) == 1 and not got[0].failed and got[0].y == 1
    assert seen["concurrency"] == h6.DAY0_CONCURRENCY < h6.CONCURRENCY


def test_v6_miner_runs_each_epoch_on_a_fresh_proxy(fake, monkeypatch):
    """#1, the miner's wiring: run_cells starts one proxy per call (per epoch)."""
    from fugal_subnet.v6 import miner_epoch
    fake(lambda n: (402, {}, 0), chat)
    starts = []
    real = h6.start_proxy
    monkeypatch.setattr(h6, "start_proxy", lambda *a, **kw: starts.append(1) or real(*a, **kw))
    run = miner_epoch.harness_epoch_cells("k", "g")
    flat = {e: (p.price_in, p.price_out) for e, p in PRICES.items()}
    assert not run([(Q_CHAT, E1)], 1, {E1: flat[E1]})[0].failed
    assert not run([(Q_CHAT, E2)], 2, flat)[0].failed
    assert len(starts) == 2


SLOW = {"kind": "constraints", "checks": [{"type": "regex", "pattern": "(a+)+$"}]}


def test_a_cell_whose_grading_runs_too_long_is_a_failed_cell(fake, monkeypatch):
    """#4 / #10: one answer that a grader cannot finish quickly is no vote, and the run
    ends on time; the other cells are graded."""
    slow_q = row([{"role": "user", "content": "Say a."}], [], SLOW, family="chat")
    fake(lambda n: (402, {}, 0),
         lambda n: (200, {"choices": [{"message": {"content": "a" * 64 + "!"}}],
                          "usage": {"prompt_tokens": 5, "completion_tokens": 30}}, 0))
    monkeypatch.setattr(h6, "GRADE_CELL_S", 1.0)
    started = time.monotonic()
    got = h6.run_epoch_cells([(slow_q, E1), (Q_CHAT, E1)], 3, PRICES, openrouter_key="k",
                             gateway_key="g")
    assert time.monotonic() - started < 20
    assert got[0].failed and got[0].cost_pd == 0
    assert not got[1].failed                     # one word ("aaaa…!") is graded: max_words 1


def test_cells_past_the_grading_deadline_are_failed(fake):
    fake(lambda n: (402, {}, 0), chat)
    rt, proxy = h6.start_proxy("k", "g", PRICES)
    try:
        got = h6.run_cells(proxy, [(Q_CHAT, E1)], 4, PRICES, grade_by=time.monotonic() - 1)
    finally:
        rt.teardown()
    assert got[0].failed


def test_grader_pool_grades_like_graders_v6_and_recovers_after_a_kill():
    from fugal_subnet import graders_v6
    ans = {"content": "one", "tool_calls": []}
    g = {"kind": "constraints", "checks": [{"type": "max_words", "n": 1}]}
    with GW.GraderPool(1) as pool:
        assert pool.grade(g, ans, False, 10) == graders_v6.grade(g, ans) == 1
        assert pool.grade(SLOW, {"content": "a" * 64 + "!", "tool_calls": []}, False, 0.5) is None
        assert pool.grade(g, {"content": "two words", "tool_calls": []}, False, 10) == 0
        assert pool.grade({"kind": "nope"}, ans, False, 10) == 0


def test_grade_worker_gets_no_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-reach-the-worker")
    w = GW._Worker()
    w._start()
    try:
        with open(f"/proc/{w.proc.pid}/environ", "rb") as f:
            env = f.read()
        assert b"OPENROUTER_API_KEY" not in env and b"must-not-reach" not in env
    finally:
        w.kill()


def test_code_cells_harden_the_td_process_before_any_answer_runs(fake, monkeypatch):
    from fugal_subnet import graders_code
    from fugal_subnet.tee import harness as v5h
    called = []
    monkeypatch.setattr(graders_code, "_harden_parent", lambda: called.append(1))
    monkeypatch.setattr(v5h, "require_code_sandbox", lambda: None)
    fake(lambda n: (402, {}, 0), chat)
    code_q = row([{"role": "user", "content": "Write f."}], [],
                 {"kind": "code_io", "entry": "function:f", "tests": [{"input": [1], "output": 2}]},
                 family="code")
    h6.run_epoch_cells([(code_q, E1)], 5, PRICES, openrouter_key="k", gateway_key="g")
    assert called == [1]
