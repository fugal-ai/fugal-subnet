"""Scenario inference_mech1 of scripts/dress_rehearsal.py: a second incentive
mechanism (mechanism 1, inference) on the real local chain, with the shipped
neurons.

    python scripts/dress_rehearsal.py --scenario inference_mech1

It runs on a subtensor v493 local chain (what finney ran on 2026-11-22), not
the v432 the other scenarios pin: v493 is where `MaxAllowedUids x mechanisms
<= 256` is enforced and where the owner's trim and count calls are what they
are on finney.

One miner and two validators, as in scenario c. The subnet owner is the
chain's Alice, whose hotkey holds UID 0: the burn UID. Every owner call is
signed by the owner itself (not through sudo), as on finney.

  A  one mechanism       the validators set the router's weights and send
                         nothing for mechanism 1
  B  the owner's calls   count 2 is refused at 256 UIDs; trim to 128; count 2;
                         the split is unset, which is 50/50
  C  two mechanisms,     the validators commit the router's weights (index
     commit-reveal on    netuid) AND mechanism 1's (index netuid + 4096), each
                         in its own storage; a second run in the same epoch
                         sends mechanism 1 nothing more
  D  commit-reveal off   so the weights land at once on a fast chain: the
                         router's vector under mechanism 0, {burn UID: 1.0}
                         under mechanism 1, and at the next chain epoch all of
                         mechanism 1's miner emission goes to the burn UID and
                         is burned

Phase D switches commit-reveal off because a validator computes a commit's
reveal round for 12 s blocks, and this chain makes a block every 0.3 s: the
round arrives hours after the chain has dropped the commit. On finney the
block time is right and the commit of phase C is what reveals.

Run from a tree without fugal_subnet/inference (an unmodified validator) the
same phases run and the mechanism-1 rows say what the chain does when no
validator sets mechanism-1 weights.
"""
from __future__ import annotations

import json
import os
import time

S = "inference_mech1"
STRIDE = 4096
PORT = 8301
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VALIDATORS = ("dr_val1", "dr_val2")


# ── chain helpers ─────────────────────────────────────────────────────────────

def _q(subtensor, name, params=None, module="SubtensorModule", block=None):
    block_hash = subtensor.substrate.get_block_hash(block) if block is not None else None
    value = subtensor.substrate.query(module, name, params or [], block_hash=block_hash)
    return getattr(value, "value", value)


def _ints(vector) -> list[int]:
    out = []
    for x in vector or []:
        if isinstance(x, dict):
            x = next(iter(x.values()))
        out.append(int(x))
    return out


def _owner_call(subtensor, function: str, params: dict) -> tuple[bool, str]:
    """An AdminUtils call signed by the subnet owner (Alice here), not sudo."""
    from scripts.setup_local_testnet import get_alice_keypair

    call = subtensor.substrate.compose_call(
        call_module="AdminUtils", call_function=function, call_params=params)
    extrinsic = subtensor.substrate.create_signed_extrinsic(call=call, keypair=get_alice_keypair())
    receipt = subtensor.substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
    if receipt.is_success:
        return True, ""
    error = getattr(receipt, "error_message", None) or {}
    return False, str(error.get("name", error) if isinstance(error, dict) else error)


def _sudo(subtensor, function: str, params: dict) -> bool:
    from scripts.setup_local_testnet import get_alice_keypair, submit_extrinsic

    inner = subtensor.substrate.compose_call(
        call_module="AdminUtils", call_function=function, call_params=params)
    outer = subtensor.substrate.compose_call(
        call_module="Sudo", call_function="sudo", call_params={"call": inner})
    return submit_extrinsic(subtensor, outer, get_alice_keypair())


def _weights_row(subtensor, netuid: int, mechid: int, uid: int) -> list[tuple[int, int]]:
    row = _q(subtensor, "Weights", [netuid + mechid * STRIDE, uid]) or []
    return [(int(a), int(b)) for a, b in row]


def _last_update(subtensor, netuid: int, mechid: int, uid: int) -> int:
    row = _q(subtensor, "LastUpdate", [netuid + mechid * STRIDE]) or []
    return int(row[uid]) if uid < len(row) else 0


def _events(subtensor, block: int) -> list[dict]:
    out = []
    for event in subtensor.substrate.get_events(block_hash=subtensor.substrate.get_block_hash(block)):
        value = event.value if hasattr(event, "value") else event
        out.append(value.get("event", {}))
    return out


def _commit_events(subtensor, block: int, hotkey: str) -> list[int]:
    """Storage indexes of the timelocked commits `hotkey` made in `block`."""
    found = []
    for event in _events(subtensor, block):
        if event.get("event_id") != "TimelockedWeightsCommitted":
            continue
        attrs = event.get("attributes")
        values = list(attrs.values()) if isinstance(attrs, dict) else list(attrs or [])
        if values and str(values[0]) == hotkey:
            found.append(int(values[1]))
    return found


def _miner_emission(subtensor, block: int, index: int) -> list[int] | None:
    """What the epoch in `block` paid miners under one mechanism's storage
    index (event IncentiveAlphaEmittedToMiners), per UID; None if no epoch."""
    for event in _events(subtensor, block):
        if event.get("event_id") == "IncentiveAlphaEmittedToMiners":
            attrs = event["attributes"]
            if int(attrs["netuid"]) == index:
                return [int(x) for x in attrs["emissions"]]
    return None


def _wait_chain_epoch(subtensor, netuid: int, after_block: int, timeout: int = 180) -> int | None:
    """The block of the first chain epoch of `netuid` that ran after `after_block`."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        last = int(_q(subtensor, "LastEpochBlock", [netuid]))
        if last > after_block:
            return last
        time.sleep(1)
    return None


def _inference_lines(name: str, results: str) -> list[dict]:
    path = os.path.join(results, name, "inference.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f.read().splitlines() if line.strip()]


def _both(entries, key) -> bool:
    return all(bool(e.get(key)) for e in entries)


# ── the scenario ──────────────────────────────────────────────────────────────

def scenario_inference_mech1(dr, report, subtensor, netuid, wallets, pool_path, procs, args):
    results = dr.RESULTS
    shipped = os.path.isdir(os.path.join(ROOT, "fugal_subnet", "inference"))
    idx1 = netuid + STRIDE
    print("\n[Scenario inference_mech1] a second mechanism: count 2, both weights, mechanism 1 burns",
          flush=True)
    if not shipped:
        print("    this tree has no fugal_subnet/inference: an UNMODIFIED validator; the "
              "mechanism-1 rows record what the chain does with nobody setting its weights",
              flush=True)

    # A local subnet's tempo (10) is no longer than the admin freeze window
    # (10), so every owner call would be refused. Test-chain configuration.
    _sudo(subtensor, "sudo_set_admin_freeze_window", {"window": 0})
    from scripts.setup_local_testnet import relax_chain_limits
    relax_chain_limits(subtensor, netuid)
    _sudo(subtensor, "sudo_set_commit_reveal_weights_enabled", {"netuid": netuid, "enabled": True})
    spec = subtensor.substrate.rpc_request("state_getRuntimeVersion", [])["result"]["specVersion"]
    report.check(S, "the chain is subtensor v493 or newer", int(spec) >= 493, f"spec {spec}")

    uid = {name: dr.uid_of(subtensor, netuid, wallets[name]) for name in (*VALIDATORS, "dr_m1")}
    hotkey = {name: wallets[name].hotkey.ss58_address for name in uid}
    owner_hotkey = str(_q(subtensor, "SubnetOwnerHotkey", [netuid]))
    burn_uid = _q(subtensor, "Uids", [netuid, owner_hotkey])
    report.check(S, "the owner hotkey holds a UID (the burn UID)", burn_uid is not None,
                 f"uid {burn_uid}")
    burn_uid = int(burn_uid or 0)

    head = dr.write_head(os.path.join(results, "head_mech1.npz"), seed=1)
    dr._launch(procs, "dr_m1", netuid, head, pool_path, PORT, "mech1")
    if not dr.wait_for_proof(procs[-1:]):
        report.check(S, "miner produces a proof", False, "no proof within timeout")
        return
    epoch = dr.wait_for_epoch(procs[-1:], subtensor)
    report.check(S, "miner and validators agree on the current epoch", epoch is not None,
                 f"epoch={epoch}")
    if not epoch:
        return

    def run(tag: str) -> list[dict]:
        return dr._run_validators_together(netuid, [(v, f"{v[3:]}_mech1") for v in VALIDATORS]) \
            if tag else []

    names = [f"{v[3:]}_mech1" for v in VALIDATORS]

    # ── A: one mechanism ──────────────────────────────────────────────────────
    entries = run("a")
    report.check(S, "A  one mechanism: both validators set the router's weights",
                 _both(entries, "set_weights_success"),
                 "; ".join(str(e.get("set_weights_msg", ""))[:60] for e in entries))
    sent = [line for name in names for line in _inference_lines(name, results)]
    untouched = all(_last_update(subtensor, netuid, 1, uid[v]) == 0 for v in VALIDATORS)
    report.check(S, "A  one mechanism: nothing is sent for mechanism 1",
                 not sent and untouched, f"inference log lines={len(sent)}")

    # ── B: the owner's calls ──────────────────────────────────────────────────
    ok, err = _owner_call(subtensor, "sudo_set_mechanism_count",
                          {"netuid": netuid, "mechanism_count": 2})
    report.check(S, "B  count 2 is refused while MaxAllowedUids is 256",
                 not ok and "TooManyUIDsPerMechanism" in err, err or "it was accepted")
    hotkeys_before = list(subtensor.metagraph(netuid).hotkeys)
    ok, err = _owner_call(subtensor, "sudo_trim_to_max_allowed_uids", {"netuid": netuid, "max_n": 128})
    report.check(S, "B  the owner trims to 128 UIDs", ok
                 and int(_q(subtensor, "MaxAllowedUids", [netuid])) == 128, err)
    report.check(S, "B  a trim that removes nobody renumbers nobody",
                 list(subtensor.metagraph(netuid).hotkeys) == hotkeys_before)
    ok, err = _owner_call(subtensor, "sudo_set_mechanism_count",
                          {"netuid": netuid, "mechanism_count": 2})
    count = int(_q(subtensor, "MechanismCountCurrent", [netuid]))
    report.check(S, "B  the owner sets mechanism count 2", ok and count == 2, err or f"count={count}")
    split = _q(subtensor, "MechanismEmissionSplit", [netuid])
    report.check(S, "B  no split is set: the chain splits emission evenly", split is None,
                 f"MechanismEmissionSplit={split}")
    if count != 2:
        return

    # ── C: two mechanisms, commit-reveal on ───────────────────────────────────
    epoch = dr.wait_for_epoch(procs[-1:], subtensor, after=epoch)
    if not epoch:
        report.check(S, "C  the miner has a proof for the next epoch", False)
        return
    entries = run("c")
    report.check(S, "C  two mechanisms: both validators verified the proof",
                 all(e.get("n_heads_valid", 0) >= 1 for e in entries),
                 str([e.get("n_heads_valid") for e in entries]))
    report.check(S, "C  two mechanisms: the router's weights are committed (commit-reveal)",
                 _both(entries, "set_weights_success") and _both(entries, "weights_confirmed_on_chain"),
                 "; ".join(str(e.get("weights_confirm_detail", ""))[:70] for e in entries))
    router_commit = {v: _last_update(subtensor, netuid, 0, uid[v]) for v in VALIDATORS}
    inference_commit = {v: _last_update(subtensor, netuid, 1, uid[v]) for v in VALIDATORS}
    report.check(S, "C  each router commit is in mechanism 0's storage (index netuid)",
                 all(netuid in _commit_events(subtensor, router_commit[v], hotkey[v])
                     for v in VALIDATORS), f"commit blocks {router_commit}")
    if shipped:
        last = [(_inference_lines(name, results) or [{}])[-1] for name in names]
        report.check(S, "C  both validators submitted mechanism 1: everything to the burn UID",
                     all(line.get("status") == "set" and line.get("uids") == [burn_uid]
                         and line.get("weights") == [1.0] and line.get("commit_reveal") is True
                         and line.get("mechanism_count") == 2 for line in last),
                     str([(line.get("status"), line.get("uids"), line.get("detail")) for line in last]))
        report.check(S, "C  each mechanism-1 commit is in its own storage (index netuid + 4096)",
                     all(inference_commit[v] > 0
                         and _commit_events(subtensor, inference_commit[v], hotkey[v]) == [idx1]
                         for v in VALIDATORS), f"commit blocks {inference_commit}")
        report.check(S, "C  the mechanism-1 commit came after the router's and did not move it",
                     all(inference_commit[v] > router_commit[v] for v in VALIDATORS),
                     f"router {router_commit}, mechanism 1 {inference_commit}")
        # The same epoch again (a retry, a restart): the router's own business
        # is its own; mechanism 1 must not be submitted a second time.
        if dr.current_epoch_id(subtensor) == epoch:
            state = os.path.join(results, names[0])
            dr.run_validator_once(VALIDATORS[0], netuid, os.path.join(state, "state.json"),
                                  os.path.join(results, f"{names[0]}.log"))
            again = (_inference_lines(names[0], results) or [{}])[-1]
            report.check(S, "C  a second run of the same epoch sends mechanism 1 nothing more",
                         again.get("status") == "already_set"
                         and _last_update(subtensor, netuid, 1, uid[VALIDATORS[0]])
                         == inference_commit[VALIDATORS[0]],
                         f"{again.get('status')}: {again.get('detail')}")
        else:
            print("    (the epoch rolled over before the rerun; the idempotency row is skipped, "
                  "tests/test_inference_mech1.py holds it)", flush=True)
    else:
        report.check(S, "C  an unmodified validator sends nothing for mechanism 1",
                     all(inference_commit[v] == 0 for v in VALIDATORS), f"{inference_commit}")

    # ── D: commit-reveal off, so the weights land ─────────────────────────────
    _sudo(subtensor, "sudo_set_commit_reveal_weights_enabled", {"netuid": netuid, "enabled": False})
    paid_miner = False
    for round_no in range(1, max(1, int(getattr(args, "inference_epochs", 3))) + 1):
        epoch = dr.wait_for_epoch(procs[-1:], subtensor, after=epoch)
        if not epoch:
            report.check(S, "D  the miner has a proof for the next epoch", False)
            return
        entries = run("d")
        router_rows = {v: _weights_row(subtensor, netuid, 0, uid[v]) for v in VALIDATORS}
        inference_rows = {v: _weights_row(subtensor, netuid, 1, uid[v]) for v in VALIDATORS}
        landed_at = max(max(_last_update(subtensor, netuid, m, uid[v]) for v in VALIDATORS)
                        for m in (0, 1))
        e_block = _wait_chain_epoch(subtensor, netuid, landed_at)
        if round_no == 1:
            report.check(S, "D  the router's weights landed under mechanism 0",
                         _both(entries, "set_weights_success")
                         and _both(entries, "weights_confirmed_on_chain")
                         and all(router_rows[v] for v in VALIDATORS),
                         "; ".join(str(e.get("weights_confirm_detail", ""))[:60] for e in entries))
            if shipped:
                report.check(S, "D  mechanism 1's weights landed: {burn UID: 1.0}",
                             all(inference_rows[v] == [(burn_uid, 65535)] for v in VALIDATORS),
                             str(inference_rows))
            else:
                report.check(S, "D  an unmodified validator leaves mechanism 1 with no weights",
                             all(not inference_rows[v] for v in VALIDATORS), str(inference_rows))
            if e_block is None:
                report.check(S, "D  a chain epoch ran after the weights landed", False)
                return
            m0 = _miner_emission(subtensor, e_block, netuid) or []
            m1 = _miner_emission(subtensor, e_block, idx1) or []
            inc1 = _ints(_q(subtensor, "Incentive", [idx1], block=e_block))
            burned = (int(_q(subtensor, "AlphaBurned", [netuid], "AlphaAssets", e_block))
                      - int(_q(subtensor, "AlphaBurned", [netuid], "AlphaAssets", e_block - 1)))
            to_burn_uid = (m0[burn_uid] if burn_uid < len(m0) else 0) + \
                          (m1[burn_uid] if burn_uid < len(m1) else 0)
            detail = (f"epoch block {e_block}: mechanism 1 paid {sum(m1)} rao "
                      f"({ {u: x for u, x in enumerate(m1) if x} }), mechanism 0 paid "
                      f"{ {u: x for u, x in enumerate(m0) if x} }, AlphaBurned +{burned}")
            report.check(S, "D  both mechanisms ran their own epoch on their own emission",
                         bool(m0) and len(m1) == len(m0) and (sum(m0) > 0), detail)
            if shipped:
                report.check(S, "D  mechanism 1's incentive is all the burn UID's",
                             bool(inc1) and inc1[burn_uid] == 65535
                             and sum(inc1) == 65535, f"Incentive[netuid+4096]={ {u: x for u, x in enumerate(inc1) if x} }")
                report.check(S, "D  all of mechanism 1's miner emission went to the burn UID",
                             sum(m1) > 0 and m1[burn_uid] == sum(m1), detail)
                report.check(S, "D  and the chain burned it (AlphaBurned grew by what the burn UID was sent)",
                             burned == to_burn_uid > 0, f"burned {burned}, sent to the burn UID {to_burn_uid}")
            else:
                report.check(S, "D  with no mechanism-1 weights its miner emission is paid to no miner",
                             sum(m1) == 0, detail)
                print(f"    unmodified validator, mechanism 1 unset: {detail}", flush=True)
        weights = entries[0].get("weights") or {}
        paid = {int(u): w for u, w in weights.items() if int(u) != burn_uid and float(w) > 0}
        if paid and e_block is not None:
            m0 = _miner_emission(subtensor, e_block, netuid) or []
            m1 = _miner_emission(subtensor, e_block, idx1) or []
            u = next(iter(paid))
            paid_miner = True
            report.check(S, "D  the router paid a miner while mechanism 1 paid it nothing",
                         u < len(m0) and m0[u] > 0 and (u >= len(m1) or m1[u] == 0),
                         f"uid {u}: mechanism 0 {m0[u] if u < len(m0) else None} rao, "
                         f"mechanism 1 {m1[u] if u < len(m1) else None} rao")
            break
    if not paid_miner:
        print("    (the router's vector stayed all-burn for these epochs, as from a cold "
              "frame; scenarios b and d cover a paid miner)", flush=True)
