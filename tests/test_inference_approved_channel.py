"""The inference relay's approved list beside the router miner's, through the two scripts.

scripts/publish_approved_entry.py and scripts/fetch_approved_entries.py carry
the router miner's list (`image-v*` tags, `approved-entry` lines,
FUGAL_TEE_MEASUREMENTS). `--list inference` gives the relay its own:
`inference-image-v*` tags, `approved-inference-entry` lines,
FUGAL_INFERENCE_TEE_MEASUREMENTS, the same signers and the same networks.

These tests hold three things:

1. Without --list both scripts behave as they did before the selector existed:
   the same outputs, messages and refusals, byte for byte, measured against
   the scripts at the commit before it (when git has that commit) and against
   a digest of those outputs recorded from it.
2. The lists cannot be interchanged in either direction: a relay tag is
   refused as a miner tag and a miner tag as a relay tag, including a line
   copied from one to the other with or without its prefix edited.
3. The signature check is the same for both: a tag signed by a key that is
   not an allowed signer, or a signed message edited afterwards, is refused
   for the relay list exactly as for the miner's (real SSH-signed git tags).
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import types
from contextlib import redirect_stderr, redirect_stdout
from datetime import date

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427"
FINNEY = "9ab870cfe60d0c61f5764966a177d9146276979e65df0dbaa8370dcd3a75f166"
TEST = "c9b5c43b57d540d0e8a321efb673b6c42d1effd011dd716934f5df2a6ff0dad8"
RELAY_F = "1" * 64
RELAY_T = "2" * 64

# The scripts as they were before --list (origin/main when this was written).
BEFORE_COMMIT = "8c8fb5b84b546032f6a2a6b49b9c6abb77a3a670"
# sha256 of the default-path observations (_observe) made with the scripts at
# BEFORE_COMMIT. A deliberate change to the miner path updates this, saying why.
BEFORE_DIGEST = "2be4e51be6b9d693fe3ab84d26dd9fecdf448721a7b2d9cf73c2cf03e4779158"


def _load(name, source: str | None = None):
    """A fresh instance of scripts/<name>.py (or of `source` in its place)."""
    path = ROOT / "scripts" / f"{name}.py"
    if source is None:
        spec = importlib.util.spec_from_file_location(f"{name}_m4_{os.urandom(4).hex()}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    mod = types.ModuleType(f"{name}_before")
    mod.__file__ = str(path)
    exec(compile(source, str(path), "exec"), mod.__dict__)  # noqa: S102 - the repo's own history
    return mod


def _before(name):
    try:
        src = subprocess.run(["git", "show", f"{BEFORE_COMMIT}:scripts/{name}.py"], cwd=ROOT,
                             check=True, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return _load(name, src)


pub, fetch = _load("publish_approved_entry"), _load("fetch_approved_entries")


class _Day(date):
    @classmethod
    def today(cls):
        return cls(2026, 11, 26)


# --- 1. the default path, before and after ----------------------------------


def _fixture_root(tmp: pathlib.Path) -> pathlib.Path:
    """A checkout-shaped directory with live and frozen miner composes, so the
    observations do not move when the repository's own composes do."""
    root = tmp / "root"
    d = root / "deploy" / "dstack"
    d.mkdir(parents=True)
    live = {"docker-compose.yaml": "services:\n  miner:\n    image: ghcr.io/x/fugal-miner@sha256:aa\n",
            "docker-compose.test.yaml": "services:\n  miner:\n    image: ghcr.io/x/fugal-miner@sha256:aa\n"
                                        "    environment: [NET=test]\n"}
    for name, text in live.items():
        (d / name).write_text(text, encoding="utf-8")
    for net, name in (("finney", "docker-compose.yaml"), ("test", "docker-compose.test.yaml")):
        (d / f"app-compose.frozen-T-{net}.json").write_bytes(
            json.dumps({"docker_compose_file": live[name], "name": "fugal"}).encode())
    (tmp / "stale.json").write_bytes(json.dumps({"docker_compose_file": "old: 1\n"}).encode())
    return root


def _call(fn, argv=None):
    out, err = io.StringIO(), io.StringIO()
    saved = sys.argv
    if argv is not None:
        sys.argv = ["x", *argv]
    try:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                kind = f"ok:{fn()!r}"
            except SystemExit as e:
                kind = f"exit:{e.code}"
    finally:
        sys.argv = saved
    return [kind, out.getvalue(), err.getvalue()]


def _observe(p, f, tmp: pathlib.Path) -> list:
    """Every default-path behaviour of both scripts that needs no network: the
    CLI's outputs, files and refusals, the formats, and fetch's selection."""
    root = _fixture_root(tmp)
    p.ROOT, p.date = str(root), _Day
    d = root / "deploy" / "dstack"
    frozen_f, frozen_t = str(d / "app-compose.frozen-T-finney.json"), str(d / "app-compose.frozen-T-test.json")
    real_f = str(ROOT / "deploy/dstack/app-compose.frozen-2026-11-03c-finney.json")
    real_t = str(ROOT / "deploy/dstack/app-compose.frozen-2026-11-03c-test.json")
    msg = tmp / "tag.txt"
    common = ["--digest", "ghcr.io/x@sha256:1", "--commit", "abc"]
    cases = {
        "live pair": common + ["--base", BASE, "--tag", "image-vX", "--tag-message", str(msg),
                               "--compose", frozen_f, "--compose", frozen_t],
        "named networks": common + ["--base", BASE, "--compose", f"test={frozen_t}",
                                    "--compose", f"finney={frozen_f}"],
        "real 03c, drift allowed": common + ["--base", BASE, "--tag", "image-vX", "--allow-drift",
                                             "--tag-message", str(msg), "--compose", real_f,
                                             "--compose", real_t],
        "real 03c, drift refused": common + ["--base", BASE, "--compose", real_f],
        "stale compose": common + ["--base", BASE, "--compose", str(tmp / "stale.json")],
        "ci skeleton": common + ["--compose", str(d / "docker-compose.yaml"), "--tag", "build-vX"],
        "message without base": common + ["--tag-message", str(msg), "--compose", frozen_f],
        "two for one network": common + ["--compose", frozen_f, "--compose", f"finney={frozen_t}"],
        "unknown network": common + ["--compose", f"mainnet={frozen_f}"],
        "inference-shaped tag": common + ["--base", BASE, "--tag", "inference-image-vX",
                                          "--tag-message", str(msg), "--compose", frozen_f],
    }
    seen = []
    for name, argv in cases.items():
        if msg.exists():
            msg.unlink()
        r = _call(p.main, argv)
        r.append(msg.read_text(encoding="utf-8") if msg.exists() else None)
        seen.append([name, r])
    entries = {"finney": f"{BASE}:{FINNEY}", "test": f"{BASE}:{TEST}"}
    files = {"finney": "a-finney.json", "test": "a-test.json"}
    seen.append(["formats", p.TAG_LINE, list(p.NETWORKS), p.tag_message("image-vX", entries, "d", "c"),
                 p.release_note("image-vX", entries, files, BASE, "d", "c"),
                 p.release_note("", {}, {"finney": "x.yaml"}, "", "d", "c"),
                 [p.network_of(s) for s in ("test=a.json", "out/docker-compose.test.yaml",
                                            "x-test-y.json", "app-compose.frozen-1-finney.json")]])

    message = p.tag_message("image-vX", entries, "d", "c")
    note = p.release_note("image-vX", entries, files, BASE, "d", "c")
    relay_like = message.replace("approved-entry", "approved-inference-entry")
    selections = {
        "finney": ("image-vX", "finney", message, note),
        "test": ("image-vX", "test", message, note),
        "no note": ("image-vX", "finney", message, ""),
        "edited note": ("image-vX", "finney", message, note.replace(FINNEY, "0" * 64)),
        "no lines": ("image-v2026.11.03c", "finney", "Miner image\n", note),
        "missing network": ("image-vX", "test", message.replace(f"approved-entry test: {BASE}:{TEST}\n", ""), ""),
        "two entries": ("image-vX", "finney", message + f"approved-entry finney: {BASE}:{'3' * 64}\n", ""),
        "relay lines only": ("inference-image-vX", "finney", relay_like, ""),
        "both kinds": ("inference-image-vX", "finney", message + relay_like, ""),
        "indented": ("image-vX", "finney", message.replace("approved-entry", " approved-entry"), ""),
        "upper case": ("image-vX", "finney", message.upper().replace("APPROVED-ENTRY", "approved-entry")
                       .replace("FINNEY", "finney").replace("TEST", "test"), ""),
    }
    for name, a in selections.items():
        seen.append([f"select {name}", _call(lambda a=a: f.select(*a))])
    seen.append(["patterns", f.TAG_LINE_RE.pattern, f.NOTE_ROW_RE.pattern, f.TAG_LINE_RE.flags,
                 f.NOTE_ROW_RE.flags])
    seen.append(["bad tag names", [_call(lambda t=t: f.fetch_tag(t, cwd=str(tmp)))
                                   for t in ("image-v1:refs/heads/main", "+image-v1", "a b", "", "../x")]])

    for name, argv, verify_ok in (("main verified", ["--tag", "image-vX", "--network", "finney"], True),
                                  ("main test", ["--tag", "image-vX", "--network", "test"], True),
                                  ("main unverified", ["--tag", "image-vX", "--network", "finney",
                                                       "--no-verify"], True),
                                  ("main bad signature", ["--tag", "image-vX", "--network", "finney"], False),
                                  ("main relay tag", ["--tag", "inference-image-vX", "--network",
                                                      "finney"], True)):
        calls = []

        def verify(tag, ok=verify_ok, calls=calls):
            calls.append(("verify", tag))
            if not ok:
                raise subprocess.CalledProcessError(1, ["git", "tag", "-v", tag])

        def run(*cmd, calls=calls, **kw):
            calls.append(cmd)
            return relay_like if "inference" in cmd[-1] else message

        f.fetch_tag = lambda tag, calls=calls: calls.append(("fetch", tag))
        f.verify_tag, f.run = verify, run
        f.release_notes = lambda tag: note
        try:
            r = _call(f.main, argv)
        except subprocess.CalledProcessError as e:
            r = ["raised", str(e)]
        seen.append([name, r, [list(c) for c in calls]])
    return json.loads(json.dumps(seen).replace(str(tmp), "<tmp>").replace(str(ROOT), "<repo>"))


def _digest(seen) -> str:
    return hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest()


def test_the_default_path_is_what_it_was_before_the_selector(tmp_path, monkeypatch):
    """No --list: the scripts' outputs, files and refusals are byte for byte
    those of the scripts before the selector existed. v0.13.0 compiles the v5.2
    block, from which fetch_approved_entries adds a note to an entry whose frozen
    compose lacks it (tests/test_approved_by_epoch.py holds the note); the selector's
    comparison is made with the block off, and the note is checked to be the only
    difference the compiled block makes."""
    from fugal_subnet import config

    compiled = _observe(_load("publish_approved_entry"), _load("fetch_approved_entries"),
                        tmp_path / "c")
    monkeypatch.setattr(config, "FINNEY_V5_2_BLOCK", None)
    after = _observe(_load("publish_approved_entry"), _load("fetch_approved_entries"), tmp_path / "a")
    if config.FINNEY_V5_2_BLOCK is None and compiled != after:
        for c, a in zip(compiled, after, strict=True):
            if c != a:
                assert "# note: " in json.dumps(c) and "does not set FUGAL_V5_2_BLOCK" in \
                    json.dumps(c), c[0]
    old_pub, old_fetch = _before("publish_approved_entry"), _before("fetch_approved_entries")
    if old_pub is not None and old_fetch is not None:
        before = _observe(old_pub, old_fetch, tmp_path / "b")
        for b, a in zip(before, after, strict=True):
            assert a == b, a[0]
    assert _digest(after) == BEFORE_DIGEST


def test_the_observations_cover_the_refusals(tmp_path):
    """The harness above exercises the refusals, not only the happy path (a
    harness that observed nothing would pass trivially)."""
    seen = _observe(_load("publish_approved_entry"), _load("fetch_approved_entries"), tmp_path)
    kinds = {row[0]: row[1][0] for row in seen if isinstance(row[1], list) and row[1]
             and isinstance(row[1][0], str)}
    assert kinds["live pair"] == "ok:0" and kinds["ci skeleton"] == "ok:0"
    assert kinds["select finney"] == f"ok:'{BASE}:{FINNEY}'"
    for name in ("real 03c, drift refused", "stale compose", "message without base",
                 "two for one network", "unknown network", "select edited note", "select no lines",
                 "select relay lines only", "select two entries"):
        assert kinds[name].startswith("exit:"), name


# --- 2. the relay list, and why it is not the miner's ----------------------

MINER_ENTRIES = {"finney": f"{BASE}:{FINNEY}", "test": f"{BASE}:{TEST}"}
RELAY_ENTRIES = {"finney": f"{BASE}:{RELAY_F}", "test": f"{BASE}:{RELAY_T}"}


def _miner_published(entries=MINER_ENTRIES, tag="image-vX"):
    files = {n: f"app-compose.frozen-x-{n}.json" for n in entries}
    return (pub.tag_message(tag, entries, "ghcr.io/x@sha256:1", "abc"),
            pub.release_note(tag, entries, files, BASE, "ghcr.io/x@sha256:1", "abc"))


def _relay_published(entries=RELAY_ENTRIES, tag="inference-image-vX"):
    files = {n: f"app-compose.frozen-x-{n}.json" for n in entries}
    return (pub.relay_tag_message(tag, entries, "ghcr.io/x/relay@sha256:2", "def"),
            pub.relay_release_note(tag, entries, files, BASE, "ghcr.io/x/relay@sha256:2", "def"))


def test_the_two_scripts_agree_on_the_relay_format():
    assert pub.RELAY_TAG_PREFIX == fetch.RELAY_TAG_PREFIX == "inference-image-v"
    assert pub.RELAY_ENV == fetch.RELAY_ENV == "FUGAL_INFERENCE_TEE_MEASUREMENTS"
    line = pub.RELAY_TAG_LINE.format(network="finney", entry=f"{BASE}:{RELAY_F}")
    assert fetch.RELAY_TAG_LINE_RE.fullmatch(line)
    assert not fetch.TAG_LINE_RE.search(line)
    assert not fetch.RELAY_TAG_LINE_RE.search(pub.TAG_LINE.format(network="finney",
                                                                  entry=f"{BASE}:{FINNEY}"))


def test_both_networks_round_trip_through_the_relay_message():
    message, note = _relay_published()
    for network, entry in RELAY_ENTRIES.items():
        assert fetch.select_relay("inference-image-vX", network, message, note) == entry
    assert "approved-entry" not in message and "FUGAL_INFERENCE_TEE_MEASUREMENTS" in note
    # The relay list is the gateway's, read from its file without a restart; the
    # note must not send validators to set it (they read no relay list).
    assert "FUGAL_GATEWAY_RELAY_APPROVED" in note and "no restart" in note
    assert "Validators:" not in note


def test_a_relay_tag_is_refused_as_a_miner_tag():
    message, note = _relay_published()
    for network in ("finney", "test"):
        with pytest.raises(SystemExit, match="carries no approved-entry lines"):
            fetch.select("inference-image-vX", network, message, note)
        # the same bytes under a miner-looking name
        with pytest.raises(SystemExit, match="carries no approved-entry lines"):
            fetch.select("image-vX", network, message, note)


def test_a_miner_tag_is_refused_as_a_relay_tag():
    message, note = _miner_published()
    with pytest.raises(SystemExit, match="is not an inference-image-v"):
        fetch.select_relay("image-vX", "finney", message, note)
    # the same bytes under a relay name: the miner lines refuse the tag
    with pytest.raises(SystemExit, match="not relay lines"):
        fetch.select_relay("inference-image-vX", "finney", message, note)


@pytest.mark.parametrize("copied", [
    f"approved-entry finney: {BASE}:{FINNEY}",               # a miner line, verbatim
    f"Approved-Inference-Entry finney: {BASE}:{FINNEY}",     # prefix re-cased
    f" approved-inference-entry finney: {BASE}:{FINNEY}",    # indented
    f"approved-inference-entry  finney: {BASE}:{FINNEY}",    # spacing changed
    f"approved-inference-entry finney: {BASE}:{FINNEY} ",    # trailing space
    f"approved-inference-entry mainnet: {BASE}:{FINNEY}",    # another network
    f"approved-entry-inference finney: {BASE}:{FINNEY}",     # prefix shuffled
])
def test_a_line_copied_into_a_relay_tag_refuses_the_tag(copied):
    message, note = _relay_published()
    with pytest.raises(SystemExit, match="not relay lines"):
        fetch.select_relay("inference-image-vX", "finney", message + copied + "\n", note)


def test_a_relay_line_copied_into_a_miner_tag_is_never_a_miner_entry():
    relay_line = pub.RELAY_TAG_LINE.format(network="finney", entry=f"{BASE}:{RELAY_F}")
    # alone: the tag approves nothing for the miner
    with pytest.raises(SystemExit, match="carries no approved-entry lines"):
        fetch.select("image-vX", "finney", f"Miner image image-vX\n\n{relay_line}\n", "")
    # beside the miner's own line: only the miner's own line is read
    message, note = _miner_published()
    assert fetch.select("image-vX", "finney", message + relay_line + "\n", note) == MINER_ENTRIES["finney"]
    # its prefix edited into the miner's: that is a different signed message
    # (test_an_edited_signed_message_is_refused_for_both_lists)


def test_an_empty_relay_tag_approves_nothing():
    for message in ("", "Relay image inference-image-vX\n\nimage: x\ncommit: y\n"):
        with pytest.raises(SystemExit, match="no approved-inference-entry lines"):
            fetch.select_relay("inference-image-vX", "finney", message, "")


def test_the_relay_list_has_the_same_networks_and_note_check():
    message, note = _relay_published({"finney": f"{BASE}:{RELAY_F}"})
    with pytest.raises(SystemExit, match="signs no relay entry for test"):
        fetch.select_relay("inference-image-vX", "test", message, note)
    with pytest.raises(SystemExit, match="differs from the signed one"):
        fetch.select_relay("inference-image-vX", "finney", message, note.replace(RELAY_F, "0" * 64))
    with pytest.raises(SystemExit, match="two different entries"):
        fetch.select_relay("inference-image-vX", "finney",
                           message + pub.RELAY_TAG_LINE.format(network="finney",
                                                               entry=f"{BASE}:{'4' * 64}") + "\n", "")


def test_the_relay_cli_refuses_another_network_and_a_miner_tag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--list", "inference", "--tag", "inference-image-vX",
                                      "--network", "mainnet"])
    with pytest.raises(SystemExit) as e:
        _load("fetch_approved_entries").main()
    assert e.value.code == 2 and "invalid choice" in capsys.readouterr().err
    f = _load("fetch_approved_entries")
    f.fetch_tag = lambda tag: pytest.fail("fetched a tag the relay list cannot use")
    monkeypatch.setattr(sys, "argv", ["x", "--list", "inference", "--tag", "image-vX",
                                      "--network", "finney"])
    with pytest.raises(SystemExit, match="reads inference-image-v"):
        f.main()


# --- publishing the relay list ----------------------------------------------

RELAY_LIVE = "services:\n  relay:\n    image: ghcr.io/x/fugal-relay@sha256:bb\n"


def _relay_root(tmp: pathlib.Path) -> pathlib.Path:
    """The fixture checkout plus a relay directory: a live relay compose and
    its frozen app-compose for each network."""
    root = _fixture_root(tmp)
    r = root / "deploy" / "relay"
    r.mkdir(parents=True)
    (r / "docker-compose.yaml").write_text(RELAY_LIVE, encoding="utf-8")
    for net in ("finney", "test"):
        (r / f"app-compose.frozen-R-{net}.json").write_bytes(
            json.dumps({"docker_compose_file": RELAY_LIVE, "name": f"relay-{net}"}).encode())
    return root


def _relay_cli(root, argv, monkeypatch):
    p = _load("publish_approved_entry")
    p.ROOT, p.date = str(root), _Day
    monkeypatch.setattr(sys, "argv", ["x", "--list", "inference", "--digest", "ghcr.io/x/relay@sha256:2",
                                      "--commit", "def", *argv])
    return p.main()


def test_the_relay_publisher_writes_what_the_relay_fetcher_reads(tmp_path, monkeypatch, capsys):
    root = _relay_root(tmp_path)
    r = root / "deploy" / "relay"
    msg = tmp_path / "relay-tag.txt"
    assert _relay_cli(root, ["--base", BASE, "--tag", "inference-image-vX", "--tag-message", str(msg),
                             "--compose", str(r / "app-compose.frozen-R-finney.json"),
                             "--compose", str(r / "app-compose.frozen-R-test.json")], monkeypatch) == 0
    note = capsys.readouterr().out
    message = msg.read_text(encoding="utf-8")
    for net in ("finney", "test"):
        want = hashlib.sha256((r / f"app-compose.frozen-R-{net}.json").read_bytes()).hexdigest()
        assert fetch.select_relay("inference-image-vX", net, message, note) == f"{BASE}:{want}"
        with pytest.raises(SystemExit, match="carries no approved-entry lines"):
            fetch.select("inference-image-vX", net, message, note)
    assert message.startswith("Relay image inference-image-vX\n")


@pytest.mark.parametrize("tag", ["image-vX", "build-vX", "", "image-v-inference"])
def test_the_relay_publisher_writes_only_relay_tags(tmp_path, monkeypatch, tag):
    root = _relay_root(tmp_path)
    with pytest.raises(SystemExit, match="publishes on an inference-image-v"):
        _relay_cli(root, ["--base", BASE, "--tag", tag, "--compose",
                          str(root / "deploy/relay/app-compose.frozen-R-finney.json")], monkeypatch)


def test_the_relay_publisher_refuses_a_router_miner_compose(tmp_path, monkeypatch):
    """Even with --allow-drift: a compose under deploy/dstack/, a copy of a
    miner frozen compose, or one embedding a miner live compose is the miner's
    image, and an entry for it would put one image on both lists."""
    root = _relay_root(tmp_path)
    miner_frozen = root / "deploy/dstack/app-compose.frozen-T-finney.json"
    copied = root / "deploy/relay/app-compose.frozen-copy-finney.json"
    shutil.copyfile(miner_frozen, copied)
    embeds = root / "deploy/relay/app-compose.frozen-embeds-finney.json"
    live = (root / "deploy/dstack/docker-compose.yaml").read_text(encoding="utf-8")
    embeds.write_bytes(json.dumps({"docker_compose_file": live, "name": "other"}).encode())
    for path, why in ((miner_frozen, "under deploy/dstack/"), (copied, "router miner's frozen compose"),
                      (embeds, "embeds a router miner's live compose")):
        for drift in ([], ["--allow-drift"]):
            with pytest.raises(SystemExit, match=why):
                _relay_cli(root, ["--base", BASE, "--tag", "inference-image-vX", *drift,
                                  "--compose", f"finney={path}"], monkeypatch)


def test_the_relay_publisher_checks_drift_against_the_relay_composes(tmp_path, monkeypatch, capsys):
    root = _relay_root(tmp_path)
    stale = root / "deploy/relay/app-compose.frozen-old-finney.json"
    stale.write_bytes(json.dumps({"docker_compose_file": "services: {}\n"}).encode())
    with pytest.raises(SystemExit, match="does not embed any live deploy/relay/"):
        _relay_cli(root, ["--base", BASE, "--tag", "inference-image-vX", "--compose", str(stale)],
                   monkeypatch)
    assert _relay_cli(root, ["--base", BASE, "--tag", "inference-image-vX", "--allow-drift",
                             "--compose", str(stale)], monkeypatch) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit, match="without approved-inference-entry lines approves nothing"):
        _relay_cli(root, ["--tag", "inference-image-vX", "--tag-message", str(tmp_path / "m.txt"),
                          "--compose", str(root / "deploy/relay/app-compose.frozen-R-finney.json")],
                   monkeypatch)


def test_the_miner_publisher_refuses_a_relay_compose_and_never_approves_one(tmp_path, monkeypatch):
    """The other direction, on the unchanged miner path: a relay compose embeds
    no live miner compose, so the miner publisher refuses it; and a validator's
    from-code entries (validator_setup) come from deploy/dstack/ only, so a
    relay compose committed in deploy/relay/ is never approved as a miner."""
    from fugal_subnet import validator_setup

    root = _relay_root(tmp_path)
    p = _load("publish_approved_entry")
    p.ROOT = str(root)
    monkeypatch.setattr(sys, "argv", ["x", "--digest", "d", "--commit", "c", "--base", BASE,
                                      "--compose", str(root / "deploy/relay/app-compose.frozen-R-finney.json")])
    with pytest.raises(SystemExit, match="does not embed any live deploy/dstack/"):
        p.main()
    relay = {hashlib.sha256(f.read_bytes()).hexdigest() for f in (root / "deploy/relay").glob("*.json")}
    for net in ("finney", "test"):
        approved = {e.split(":")[1] for e, _ in validator_setup.frozen_compose_entries(net, str(root))}
        assert approved and not approved & relay
    # and in this checkout, whatever relay composes it ships
    shipped = {hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT / "deploy").rglob("*.json")
               if "dstack" not in f.relative_to(ROOT / "deploy").parts}
    for net in ("finney", "test"):
        approved = {e.split(":")[1] for e, _ in validator_setup.frozen_compose_entries(net)}
        assert not approved & shipped


# --- 3. the same signature check, on real signed tags ------------------------


def _git(*a, cwd, check=True):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=True,
                          timeout=60)


@pytest.fixture
def signed_repo(tmp_path, monkeypatch):
    """An origin with SSH-signed tags and a clone of it, a trust root naming one
    key, and a second key that is not in it."""
    if shutil.which("ssh-keygen") is None:
        pytest.skip("ssh-keygen is not installed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    keys = tmp_path / "keys"
    keys.mkdir()
    for name in ("allowed", "stranger"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name,
                        "-f", str(keys / name)], check=True, capture_output=True, timeout=60)
    pubkey = (keys / "allowed.pub").read_text(encoding="utf-8").split()
    (keys / "allowed_signers").write_text(
        f'release@example.com namespaces="git" {pubkey[0]} {pubkey[1]}\n', encoding="utf-8")
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    _git("init", "-q", "-b", "main", str(origin), cwd=tmp_path)
    for k, v in (("user.email", "release@example.com"), ("user.name", "release"),
                 ("gpg.format", "ssh")):
        _git("config", k, v, cwd=origin)
    _git("commit", "-q", "--allow-empty", "-m", "a", cwd=origin)

    def sign(tag, message, key="allowed"):
        path = tmp_path / f"{tag}.msg"
        path.write_text(message, encoding="utf-8")
        _git("-c", f"user.signingkey={keys / key}", "tag", "-s", tag, "-F", str(path), cwd=origin)

    relay_msg, relay_note = _relay_published()
    miner_msg, miner_note = _miner_published()
    sign("inference-image-vA", relay_msg)
    sign("inference-image-vS", relay_msg, key="stranger")
    sign("image-vA", miner_msg)
    sign("image-vS", miner_msg, key="stranger")
    _git("tag", "-a", "inference-image-vU", "-m", relay_msg, cwd=origin)    # unsigned
    _git("tag", "-a", "image-vU", "-m", miner_msg, cwd=origin)
    # An allowed signer's relay tag whose message was edited afterwards: the
    # relay line's prefix turned into the miner's, the signature kept.
    raw = _git("cat-file", "tag", "inference-image-vA", cwd=origin).stdout
    forged = raw.replace("approved-inference-entry", "approved-entry").replace(
        "tag inference-image-vA", "tag image-vF")
    obj = subprocess.run(["git", "mktag"], input=forged, cwd=origin, check=True,
                         capture_output=True, text=True, timeout=60).stdout.strip()
    _git("update-ref", "refs/tags/image-vF", obj, cwd=origin)
    _git("clone", "-q", str(origin), str(clone), cwd=tmp_path)
    for t in [t for t in _git("tag", "-l", cwd=clone).stdout.split() if t]:
        _git("tag", "-d", t, cwd=clone)                                       # fetch_tag brings each

    notes = {"inference-image-vA": relay_note, "inference-image-vS": relay_note,
             "inference-image-vU": relay_note, "image-vA": miner_note, "image-vS": miner_note,
             "image-vU": miner_note, "image-vF": ""}

    def cli(*argv):
        f = _load("fetch_approved_entries")
        f.ROOT, f.KEYS = str(clone), str(keys)
        real_fetch = f.fetch_tag
        f.fetch_tag = lambda tag: real_fetch(tag, cwd=str(clone))
        f.release_notes = lambda tag: notes[tag]                             # no network
        monkeypatch.setattr(sys, "argv", ["x", *argv])
        return f.main()

    return cli


def test_an_allowed_signers_tags_verify_and_print_their_own_variable(signed_repo, capsys):
    assert signed_repo("--list", "inference", "--tag", "inference-image-vA", "--network", "finney") == 0
    out = capsys.readouterr()
    assert out.out == f"FUGAL_INFERENCE_TEE_MEASUREMENTS={RELAY_ENTRIES['finney']}\n"
    assert "signature verified" in out.err
    assert signed_repo("--tag", "image-vA", "--network", "test") == 0
    assert capsys.readouterr().out == f"FUGAL_TEE_MEASUREMENTS={MINER_ENTRIES['test']}\n"


def test_a_signed_tag_of_one_list_is_refused_by_the_other(signed_repo):
    with pytest.raises(SystemExit, match="carries no approved-entry lines"):
        signed_repo("--tag", "inference-image-vA", "--network", "finney")
    with pytest.raises(SystemExit, match="reads inference-image-v"):
        signed_repo("--list", "inference", "--tag", "image-vA", "--network", "finney")


@pytest.mark.parametrize("args", [
    ("--list", "inference", "--tag", "inference-image-vS"),    # relay, signed by a stranger
    ("--list", "inference", "--tag", "inference-image-vU"),    # relay, unsigned
    ("--tag", "image-vS"),                                     # miner, signed by a stranger
    ("--tag", "image-vU"),                                     # miner, unsigned
])
def test_a_tag_no_allowed_signer_signed_is_refused_for_both_lists(signed_repo, capsys, args):
    with pytest.raises(subprocess.CalledProcessError):
        signed_repo(*args, "--network", "finney")
    assert "FUGAL_" not in capsys.readouterr().out


def test_an_edited_signed_message_is_refused_for_both_lists(signed_repo, capsys):
    """A relay line copied into a miner tag with its prefix edited is a
    different message, and the allowed signer's signature no longer covers it."""
    with pytest.raises(subprocess.CalledProcessError):
        signed_repo("--tag", "image-vF", "--network", "finney")
    assert "FUGAL_" not in capsys.readouterr().out
