#!/usr/bin/env python3
"""Write deploy/relay/requirements.txt from the repository's uv.lock.

    python deploy/relay/lock_requirements.py            # check, exit 1 on a difference
    python deploy/relay/lock_requirements.py --write    # rewrite the file

The relay image installs two libraries and what they need, not the whole
project (no torch, no chain SDK): every byte in the image is measured surface.
The versions and hashes are not chosen here. They are read out of uv.lock, the
file the rest of the repository installs from, so the relay runs the same
aiohttp and cryptography the tests ran. tests/test_inference_relay_image.py
fails when requirements.txt is not what this script writes.

Only wheels for the image's platform (CPython 3.12, Linux x86-64, glibc) are
listed, so the image build never compiles anything.
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from packaging.markers import Marker
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent.parent / "uv.lock"
OUT = HERE / "requirements.txt"

# What the relay imports that is not the standard library.
ROOTS = ("aiohttp", "cryptography")

# The image: the Dockerfile's base is CPython 3.12 on Debian (glibc), amd64.
TARGET = {
    "implementation_name": "cpython",
    "implementation_version": "3.12.0",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "platform_release": "",
    "platform_system": "Linux",
    "platform_version": "",
    "python_full_version": "3.12.0",
    "python_version": "3.12",
    "sys_platform": "linux",
    "extra": "",
}
_MINOR = 12


def _wheel_fits(filename: str) -> bool:
    _name, _version, _build, tags = parse_wheel_filename(filename)
    for tag in tags:
        if tag.platform != "any" and not (
                tag.platform.endswith("x86_64") and tag.platform.startswith("manylinux")):
            continue
        if tag.interpreter in ("py3", "py2.py3") and tag.abi == "none":
            return True
        if tag.interpreter == f"cp3{_MINOR}" and tag.abi in (f"cp3{_MINOR}", "abi3", "none"):
            return True
        if tag.abi == "abi3" and tag.interpreter.startswith("cp3") \
                and tag.interpreter[3:].isdigit() and int(tag.interpreter[3:]) <= _MINOR:
            return True
    return False


def closure(lock: dict) -> dict[str, dict]:
    """{name: its package table} for ROOTS and everything they need on TARGET."""
    packages = {p["name"]: p for p in lock["package"]}
    out: dict[str, dict] = {}
    todo = list(ROOTS)
    while todo:
        name = todo.pop()
        if name in out:
            continue
        out[name] = packages[name]
        for dep in packages[name].get("dependencies", ()):
            if "marker" in dep and not Marker(dep["marker"]).evaluate(TARGET):
                continue
            todo.append(dep["name"])
    return out


def render(lock_text: str | None = None) -> str:
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8") if lock_text is None else lock_text)
    lines = [
        "# Written by deploy/relay/lock_requirements.py from uv.lock. Do not edit by hand:",
        "# change the lock, then run that script with --write.",
        "# Installed with --require-hashes --no-deps: this is the whole set, and nothing",
        "# is resolved or built when the image is made.",
    ]
    for name, package in sorted(closure(lock).items()):
        hashes = sorted(w["hash"] for w in package.get("wheels", ())
                        if _wheel_fits(w["url"].rsplit("/", 1)[-1]))
        if not hashes:
            raise SystemExit(f"{name} {package['version']}: uv.lock has no wheel for the image's "
                             "platform; the image must not build from source")
        lines.append(f"{name}=={package['version']} \\")
        lines.extend(f"    --hash={h} \\" for h in hashes[:-1])
        lines.append(f"    --hash={hashes[-1]}")
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    if "--write" in sys.argv[1:]:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")
        return 0
    if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
        print(f"{OUT} is not what uv.lock gives; run with --write", file=sys.stderr)
        return 1
    print(f"{OUT} matches uv.lock")
    return 0


if __name__ == "__main__":
    sys.exit(main())
