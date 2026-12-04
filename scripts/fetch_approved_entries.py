#!/usr/bin/env python3
"""Verify a signed release tag and print the approved entry it carries for one network.

The validator side of docs/APPROVED_ENTRY_ROTATION.md's publication channel
(diligence 2026-10, finding 7). An approved entry is only evidence if the
operator can trace it to a signed statement by the team: this fetches the
tag, verifies its signature against the allowed signers in deploy/keys/
(SSH or GPG public keys committed to the repository, so the trust root is in
the same reviewed history as the code), and reads the entry from the SIGNED
TAG MESSAGE (`approved-entry <network>: <entry>` lines, written by
scripts/publish_approved_entry.py). The release note is a mirror for people:
if it names a different entry for the network, this refuses. A tag whose
message carries no entry lines (image-v2026.11.03b and 03c, published before this format) is
refused: its entry is not part of what was signed.

It never writes to the validator's environment: that step is the operator's,
deliberately.

    python scripts/fetch_approved_entries.py --tag image-v<date> --network finney
    # -> FUGAL_TEE_MEASUREMENTS=<base>:<compose_hash>

Requires `git` and network access; no API spend. The release note (a
mirror, cross-checked) is read with the GitHub CLI when it is installed and
from GitHub's public API otherwise; if neither answers, the signed message
alone decides, with a warning.

`--list inference` reads the inference relay's list instead, with the same
signature check against the same signers and the same networks: only an
`inference-image-v*` tag, only its `approved-inference-entry <network>:`
lines, and a tag that also signs a router miner line is refused. It prints
the FUGAL_INFERENCE_TEE_MEASUREMENTS line. Without --list nothing changes.

    python scripts/fetch_approved_entries.py --list inference \\
        --tag inference-image-v<date> --network finney
    # -> FUGAL_INFERENCE_TEE_MEASUREMENTS=<base>:<compose_hash>
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = os.path.join(ROOT, "deploy", "keys")
_ENTRY = r"[0-9a-f]{64}:[0-9a-f]{64}"
# Mirrors publish_approved_entry.TAG_LINE.
TAG_LINE_RE = re.compile(rf"^approved-entry (finney|test): ({_ENTRY})$", re.M)
NOTE_ROW_RE = re.compile(rf"^\| (finney|test) \| `({_ENTRY})` \|", re.M)
# The inference relay's list. Mirrors publish_approved_entry.RELAY_TAG_PREFIX,
# RELAY_TAG_LINE and RELAY_ENV.
RELAY_TAG_PREFIX = "inference-image-v"
RELAY_TAG_LINE_RE = re.compile(rf"^approved-inference-entry (finney|test): ({_ENTRY})$", re.M)
RELAY_ENV = "FUGAL_INFERENCE_TEE_MEASUREMENTS"
# Any line that looks like it names an approved entry, of either list or a
# mangled copy of one: in a relay tag every such line must be a relay line.
_ANY_ENTRY_LINE = re.compile(r"^[ \t]*approved\S*[ \t].*$", re.M | re.I)


def run(*cmd, **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120, **kw).stdout


_TAG_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def fetch_tag(tag: str, cwd: str = ROOT) -> None:
    """Fetch `tag` from origin, replacing a local copy that differs.

    A tag the team moved (a build tag later signed under the same name) made a
    plain `git fetch --tags` refuse with `would clobber existing tag`, so a
    validator that fetched early could not approve (Fable review, item 8).
    Taking the remote's tag is safe: its signature is verified after this,
    against the committed signers, and that is what is trusted."""
    if not _TAG_NAME.match(tag) or ".." in tag:
        raise SystemExit(f"{tag!r} is not a release tag name")
    run("git", "fetch", "--no-tags", "origin", f"+refs/tags/{tag}:refs/tags/{tag}", cwd=cwd)


def _api_release_body(owner: str, repo: str, tag: str) -> str:
    import json
    import urllib.request

    url = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "fugal-fetch-approved-entries"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https URL
        return json.loads(r.read(1 << 20).decode("utf-8")).get("body") or ""


def release_notes(tag: str, cwd: str = ROOT) -> str:
    """The release note's body: through `gh` if installed, else the public
    API; "" (with a warning) if neither answers. The note is only a mirror."""
    try:
        return run("gh", "release", "view", tag, "--json", "body", "--jq", ".body", cwd=cwd)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        url = run("git", "remote", "get-url", "origin", cwd=cwd).strip()
        m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", url)
        if not m:
            raise ValueError(f"origin {url!r} is not a GitHub repository")
        return _api_release_body(m.group(1), m.group(2), tag)
    except Exception as e:  # noqa: BLE001 - the note is a mirror; the signature decides
        print(f"# release note for {tag} unreadable ({e}); using the signed message alone",
              file=sys.stderr)
        return ""


def verify_tag(tag: str) -> None:
    """git tag -v, with the committed allowed-signers as the only trust root."""
    signers = os.path.join(KEYS, "allowed_signers")
    if not os.path.exists(signers):
        raise SystemExit(f"{signers} is missing: no trust root to verify {tag} against")
    run("git", "-c", f"gpg.ssh.allowedSignersFile={signers}", "tag", "-v", tag, cwd=ROOT)


def entries(text: str, pattern: re.Pattern) -> dict[str, str]:
    """{network: entry}; a network named twice with different entries is an error."""
    out: dict[str, str] = {}
    for network, entry in pattern.findall(text):
        if out.get(network, entry) != entry:
            raise SystemExit(f"two different entries for {network}: {out[network]} and {entry}")
        out[network] = entry
    return out


def select(tag: str, network: str, tag_message: str, notes: str) -> str:
    """The entry for `network` from the signed tag message, cross-checked against the note."""
    signed = entries(tag_message, TAG_LINE_RE)
    if not signed:
        raise SystemExit(
            f"{tag}'s signed tag message carries no approved-entry lines: its entry is only in "
            "the release note, which the signature does not cover. Not approvable from this "
            "tool; keep the entry you already run, or use a release from "
            "scripts/publish_approved_entry.py (docs/APPROVED_ENTRY_ROTATION.md)."
        )
    if network not in signed:
        raise SystemExit(f"{tag} signs no entry for {network} (it has: {', '.join(sorted(signed))})")
    mirrored = entries(notes, NOTE_ROW_RE).get(network)
    if mirrored is not None and mirrored != signed[network]:
        raise SystemExit(f"{tag}: the release note's {network} entry {mirrored} differs from the "
                         f"signed one {signed[network]}; refusing both")
    return signed[network]


def select_relay(tag: str, network: str, tag_message: str, notes: str) -> str:
    """select() for the inference relay's list. The tag must be an
    inference-image-v* tag, every entry-like line of its signed message must be
    an `approved-inference-entry` line (a router miner line, or one copied
    across with its prefix edited, refuses the whole tag), and the note is
    cross-checked as for the router miner's list."""
    if not tag.startswith(RELAY_TAG_PREFIX):
        raise SystemExit(f"{tag} is not an {RELAY_TAG_PREFIX}* tag: relay entries are read only "
                         "from those (the router miner's image-v* tags carry its list)")
    stray = [line.strip() for line in _ANY_ENTRY_LINE.findall(tag_message)
             if not RELAY_TAG_LINE_RE.fullmatch(line)]
    if stray:
        raise SystemExit(f"{tag}'s signed message has entry lines that are not relay lines "
                         f"({stray[0]!r}): a relay tag signs approved-inference-entry lines "
                         "only. Refusing the tag")
    signed = entries(tag_message, RELAY_TAG_LINE_RE)
    if not signed:
        raise SystemExit(f"{tag}'s signed tag message carries no approved-inference-entry lines: "
                         "it approves no relay image")
    if network not in signed:
        raise SystemExit(f"{tag} signs no relay entry for {network} "
                         f"(it has: {', '.join(sorted(signed))})")
    mirrored = entries(notes, NOTE_ROW_RE).get(network)
    if mirrored is not None and mirrored != signed[network]:
        raise SystemExit(f"{tag}: the release note's {network} entry {mirrored} differs from the "
                         f"signed one {signed[network]}; refusing both")
    return signed[network]


def v5_2_note(entry: str, network: str, cfg=None, root: str = ROOT) -> str | None:
    """A note for the operator when `entry` names a frozen compose in this
    checkout that does not carry the v5.2 block in force for `network`
    (finney: the compiled FINNEY_V5_2_BLOCK; test: FUGAL_V5_2_BLOCK). The
    validator approves such a compose from the code only for epochs before
    v5.2's first epoch, but an entry in FUGAL_TEE_MEASUREMENTS is never cut.
    None when no v5.2 block applies or the compose is not one of them."""
    try:
        sys.path.insert(0, root)
        from fugal_subnet import validator_setup as vs
        if cfg is None:
            from fugal_subnet import config as cfg
    except Exception:  # noqa: BLE001 - a note, never a reason to refuse
        return None
    block = getattr(cfg, "FINNEY_V5_2_BLOCK" if network == "finney" else "V5_2_BLOCK_ENV", None)
    if block is None:
        return None
    name = vs.env_entries_without_v5_2([entry], [], block, root).get(entry)
    if name is None:
        return None
    return (f"# note: {name} does not set {vs.V5_2_COMPOSE_VARIABLE}={block}. A validator on "
            "this release approves it from the code for epochs before protocol v5.2's first "
            "epoch only; put in FUGAL_TEE_MEASUREMENTS it stays approved after that epoch. "
            "Leave it out (the code approves it until then).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--network", required=True, choices=("finney", "test"),
                    help="which network's entry to print (finney/70 or test/552)")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the signature check (reading only; never for approval)")
    ap.add_argument("--list", choices=("miner", "inference"), default="miner",
                    help="which approved list: the router miner's (default, image-v*, "
                         "FUGAL_TEE_MEASUREMENTS) or the inference relay's "
                         "(inference-image-v*, FUGAL_INFERENCE_TEE_MEASUREMENTS)")
    args = ap.parse_args()
    if args.list == "inference":
        return relay_main(args)

    fetch_tag(args.tag)
    if args.no_verify:
        print(f"# tag {args.tag}: signature NOT verified (--no-verify); do not approve from this",
              file=sys.stderr)
    else:
        verify_tag(args.tag)
        print(f"# tag {args.tag}: signature verified against deploy/keys/allowed_signers",
              file=sys.stderr)
    message = run("git", "tag", "-l", "--format=%(contents)", args.tag, cwd=ROOT)
    notes = release_notes(args.tag)
    entry = select(args.tag, args.network, message, notes)
    note = v5_2_note(entry, args.network)
    if note:
        print(note, file=sys.stderr)
    print(f"FUGAL_TEE_MEASUREMENTS={entry}")
    return 0


def relay_main(args) -> int:
    """main() for --list inference: the same fetch and signature check, the
    relay's tag and lines, and its own variable."""
    if not args.tag.startswith(RELAY_TAG_PREFIX):
        raise SystemExit(f"--list inference reads {RELAY_TAG_PREFIX}* tags, not {args.tag!r}")
    fetch_tag(args.tag)
    if args.no_verify:
        print(f"# tag {args.tag}: signature NOT verified (--no-verify); do not approve from this",
              file=sys.stderr)
    else:
        verify_tag(args.tag)
        print(f"# tag {args.tag}: signature verified against deploy/keys/allowed_signers",
              file=sys.stderr)
    message = run("git", "tag", "-l", "--format=%(contents)", args.tag, cwd=ROOT)
    notes = release_notes(args.tag)
    print(f"{RELAY_ENV}={select_relay(args.tag, args.network, message, notes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
