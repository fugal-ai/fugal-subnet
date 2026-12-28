"""Protocol v6's section of the consensus digest: every v6 constant registered, every v6
consensus file pinned, and the digest moves when either changes."""
from __future__ import annotations

from fugal_subnet import consensus_v6, fingerprint
from fugal_subnet.v6 import constants as K


def test_every_v6_constant_is_registered():
    names = {n for n in vars(K) if n.isupper() and not n.startswith("_")}
    assert names == set(consensus_v6.REGISTERED["fugal_subnet.v6.constants"])


def test_the_section_is_complete_and_names_every_v6_module():
    assert consensus_v6.problems() == []
    files = consensus_v6.section()["files"]
    for role in ("graders_v6", "v6_batch", "v6_epoch", "v6_seat", "v6_menu", "tee_harness_v6"):
        assert files[role] and len(files[role]) == 64


def test_the_digest_covers_the_v6_section(monkeypatch):
    fp = fingerprint.environment_fingerprint(v6=True)
    base = fingerprint.consensus_digest(fp)
    assert base != fingerprint.consensus_digest(fingerprint.environment_fingerprint())
    moved = dict(fp, v6=dict(fp["v6"], constants=dict(fp["v6"]["constants"],
                                                      **{"fugal_subnet.v6.constants:L_NUM": "13"})))
    assert fingerprint.consensus_digest(moved) != base
    files = dict(fp["v6"]["files"], graders_v6="0" * 64)
    assert fingerprint.consensus_digest(dict(fp, v6=dict(fp["v6"], files=files))) != base
