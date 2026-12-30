"""The relay's image definition and compose, read as files.

Nothing here builds or runs an image. What is held: the image installs
exactly what uv.lock pins, it copies every file the relay imports and none it
does not need, the relay's imports stay light, and the compose pins its image
by digest and passes nothing that names an upstream or switches attestation
off.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "relay"
DOCKERFILE = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (DEPLOY / "docker-compose.yaml").read_text(encoding="utf-8")

# What the relay may import of this repository. Anything else in the list the
# subprocess below prints is a new dependency of a sealed image: add it here
# and to the Dockerfile together, on purpose.
#   fugal_subnet.inference.*   the package itself (its parent package loads too)
#   tee.dstack_client          the guest agent socket
#   tee.provision              the sealed channel's primitives
#   tee.runtime, config        the synthetic quote of mock mode only
MAY_IMPORT = {
    "fugal_subnet", "fugal_subnet.config", "fugal_subnet.tee",
    "fugal_subnet.tee.dstack_client", "fugal_subnet.tee.provision", "fugal_subnet.tee.runtime",
}
HEAVY = ("torch", "numpy", "transformers", "bittensor", "datasets", "pydantic")


def _loaded_by_the_relay(path: pathlib.Path = ROOT) -> dict:
    """Run the relay's imports in a fresh interpreter, both attestation paths
    included, and report what was loaded. `path` is the tree on PYTHONPATH."""
    code = (
        "import json, sys\n"
        "import fugal_subnet.inference.relay.__main__\n"
        "from fugal_subnet.inference.relay.identity import Identity\n"
        "Identity(mock=True).quote(bytes(64))\n"
        "import fugal_subnet.tee.dstack_client\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=path, capture_output=True, text=True,
                         timeout=120, env={"PYTHONPATH": str(path), "PATH": ""})
    assert out.returncode == 0, out.stderr
    modules = json.loads(out.stdout.strip().splitlines()[-1])
    return {"ours": {m for m in modules if m.split(".")[0] in ("fugal_subnet", "neurons")},
            "top": {m.split(".")[0] for m in modules}}


def _copies() -> list[tuple[list[str], str]]:
    """Each COPY line of the Dockerfile as (source paths, destination)."""
    text = DOCKERFILE.replace("\\\n", " ")
    return [(line.split()[1:-1], line.split()[-1]) for line in text.splitlines()
            if line.startswith("COPY ")]


def _copied_paths() -> list[str]:
    """Every source path a COPY line of the Dockerfile names."""
    return [src for sources, _ in _copies() for src in sources]


# The validator's side of the package: none of it belongs in the relay's image.
VALIDATOR_SIDE = ("mech1", "scoring", "activation", "artifact", "pool", "ledger_scorer",
                  "attacks", "approved")


def _safety():
    spec = importlib.util.spec_from_file_location("check_safety_invariants",
                                                  ROOT / "scripts" / "check_safety_invariants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_relay_imports_nothing_heavy_and_only_what_is_listed():
    loaded = _loaded_by_the_relay()
    assert not loaded["top"] & set(HEAVY), "the relay image would need these"
    outside = {m for m in loaded["ours"]
               if not (m == "fugal_subnet.inference" or m.startswith("fugal_subnet.inference."))}
    assert outside == MAY_IMPORT, sorted(outside ^ MAY_IMPORT)
    package = {m for m in loaded["ours"] - outside
               if not m.startswith("fugal_subnet.inference.relay")}
    assert package == {"fugal_subnet.inference"}, (
        "the relay loads the validator's side of the package", sorted(package))
    assert "aiohttp" in loaded["top"] and "cryptography" in loaded["top"]


def test_the_dockerfile_copies_every_file_the_relay_imports_and_no_more():
    copied = _copied_paths()
    assert all(not p.startswith("/") and ".." not in p for p in copied)
    for module in sorted(_loaded_by_the_relay()["ours"]):
        relative = module.replace(".", "/")
        candidates = [relative + ".py", relative + "/__init__.py"]
        path = next(c for c in candidates if (ROOT / c).exists())
        assert any(path == c or (c.endswith("/") and path.startswith(c)) for c in copied), \
            f"{path} is imported by the relay but not copied into its image"
    # only the relay's own package is copied whole; the rest is named file by file
    assert [c for c in copied if c.endswith("/")] == ["fugal_subnet/inference/relay/"]
    assert set(copied) == {
        "deploy/relay/requirements.txt", "fugal_subnet/__init__.py", "fugal_subnet/config.py",
        "fugal_subnet/tee/__init__.py", "fugal_subnet/tee/dstack_client.py",
        "fugal_subnet/tee/provision.py", "fugal_subnet/tee/runtime.py",
        "fugal_subnet/inference/__init__.py", "fugal_subnet/inference/relay/"}
    for forbidden in ("neurons", "scripts", "data", "tests", ".env"):
        assert not any(c.split("/")[0] == forbidden for c in copied)
    # the upstream list rides with the package it is beside
    assert (ROOT / "fugal_subnet/inference/relay/upstreams.json").is_file()


def test_the_images_copied_paths_are_within_the_relays_import_list():
    """Every code path the image copies is a module the relay may import
    (MECH1_RELAY_MAY_IMPORT), the relay package itself, or a package
    `__init__` on the relay package's import path. The validator's scorer
    and its attack suite are not in the image."""
    safety = _safety()
    relay = safety.MECH1_RELAY_PACKAGE
    parents = {".".join(relay.split(".")[:i]) for i in range(1, relay.count(".") + 1)}
    allowed = set(safety.MECH1_RELAY_MAY_IMPORT) | parents
    for path in _copied_paths():
        if path == "deploy/relay/requirements.txt":
            continue
        assert path.startswith("fugal_subnet/"), path
        if path.endswith("/"):
            module = path.rstrip("/").replace("/", ".")
            assert module == relay, f"{path}: only the relay package is copied whole"
            continue
        assert path.endswith(".py"), path
        module = path[:-3].replace("/", ".").removesuffix(".__init__")
        assert module in allowed, f"{path} ({module}) is not on the relay's import list"
    for name in VALIDATOR_SIDE:
        file = f"fugal_subnet/inference/{name}.py"
        assert (ROOT / file).is_file() and not any(
            file == c or (c.endswith("/") and file.startswith(c)) for c in _copied_paths()), file
    assert parents == {"fugal_subnet", "fugal_subnet.inference"}


def test_the_relay_runs_from_exactly_the_files_the_image_copies(tmp_path):
    """The COPY lines laid out as the image lays them out (no image is built):
    the relay's imports, both attestation paths, succeed from that tree alone
    and load nothing of the validator's side."""
    import shutil

    app = tmp_path / "app"
    for sources, dest in _copies():
        assert dest.startswith("/app/")
        target = app / dest[len("/app/"):]
        for src in sources:
            if src == "deploy/relay/requirements.txt":
                continue
            if src.endswith("/"):
                shutil.copytree(ROOT / src, target, ignore=shutil.ignore_patterns("__pycache__"),
                                dirs_exist_ok=True)
            else:
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / src, target / pathlib.Path(src).name)
    assert not (app / "fugal_subnet" / "inference" / "attacks.py").exists()
    loaded = _loaded_by_the_relay(app)
    assert not {f"fugal_subnet.inference.{n}" for n in VALIDATOR_SIDE} & loaded["ours"]
    assert "fugal_subnet.inference.relay.server" in loaded["ours"]


def test_the_image_is_built_from_the_miners_base_by_digest_and_runs_unprivileged():
    base = [ln for ln in DOCKERFILE.splitlines() if ln.startswith("FROM ")]
    miner_base = [ln for ln in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
                  if ln.startswith("FROM ")]
    assert base == miner_base and re.search(r"@sha256:[0-9a-f]{64}$", base[0])
    assert "--require-hashes" in DOCKERFILE and "--no-deps" in DOCKERFILE
    for mutable in ("apt-get", "curl ", "wget ", "pip install -U", "uv sync", "git clone"):
        assert mutable not in DOCKERFILE, f"{mutable!r}: the image installs only pinned wheels"
    assert "USER 10001:10001" in DOCKERFILE
    assert DOCKERFILE.strip().splitlines()[-1] == \
        'ENTRYPOINT ["/app/.venv/bin/python", "-m", "fugal_subnet.inference.relay"]'


def test_requirements_are_exactly_what_the_lock_gives():
    spec = importlib.util.spec_from_file_location("relay_lock_requirements",
                                                  DEPLOY / "lock_requirements.py")
    lock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lock)
    text = (DEPLOY / "requirements.txt").read_text(encoding="utf-8")
    assert text == lock.render(), (
        "deploy/relay/requirements.txt is not what uv.lock gives: run "
        "`python deploy/relay/lock_requirements.py --write`")
    pins = re.findall(r"^([a-z0-9-]+)==(\S+) \\$", text, re.M)
    assert {"aiohttp", "cryptography", "yarl", "multidict"} <= {name for name, _ in pins}
    assert not {name for name, _ in pins} & set(HEAVY)
    # every requirement carries at least one hash, and nothing is unpinned
    blocks = re.split(r"\n(?=[a-z0-9-]+==)", text.split("\n", 4)[4])
    assert len(blocks) == len(pins) and all("--hash=sha256:" in b for b in blocks)


def test_the_installed_libraries_are_the_pinned_ones():
    """The tests above exercised the relay on the versions the image installs."""
    from importlib.metadata import version

    text = (DEPLOY / "requirements.txt").read_text(encoding="utf-8")
    for name, pinned in re.findall(r"^([a-z0-9-]+)==(\S+) \\$", text, re.M):
        assert version(name) == pinned, name


def _service() -> str:
    assert COMPOSE.count("\nservices:\n") == 1
    return COMPOSE.split("\nservices:\n", 1)[1]


def _live_lines() -> list[str]:
    return [ln.split("#", 1)[0].rstrip() for ln in _service().splitlines()
            if ln.split("#", 1)[0].strip()]


def test_the_compose_pins_the_image_by_digest_and_names_no_upstream():
    lines = _live_lines()
    images = [ln.strip() for ln in lines if ln.strip().startswith("image:")]
    assert len(images) == 1
    assert re.fullmatch(r"image: ghcr\.io/fugal-ai/fugal-inference-relay@sha256:[0-9a-f]{64}",
                        images[0])
    live = "\n".join(lines)
    assert "--mock-attestation" not in live, "a released relay never runs mock attestation"
    for word in ("UPSTREAM", "upstream", "HOST", "_BASE", "API_KEY", "SECRET", "PROXY", "env_file"):
        assert word not in live, f"the compose sets {word}"
    assert re.findall(r"^\s+- (\S+=\S+)$", live, re.M) == ["PYTHONUNBUFFERED=1"]
    # one mount: the guest agent socket. The relay keeps no state.
    assert re.findall(r"^\s+- (/\S+:\S+)$", live, re.M) == \
        ["/var/run/dstack.sock:/var/run/dstack.sock"]
    assert "\nvolumes:" not in "\n" + "\n".join(
        ln for ln in lines if not ln.startswith(" ")), "no named volume"
    assert re.findall(r'^\s+- "(\d+:\d+)"', live, re.M) == ["8443:8443", "8444:8444"]


def test_the_compose_starts_the_relay_with_flags_the_relay_has():
    from fugal_subnet.inference.relay import server

    lines = _live_lines()
    start = lines.index("    entrypoint:")
    words = [ln.strip()[2:].strip('"') for ln in lines[start + 1:] if ln.startswith("      - ")]
    assert words[:3] == ["/app/.venv/bin/python", "-m", "fugal_subnet.inference.relay"]
    args = server.build_parser().parse_args(words[3:])
    assert (args.port, args.provision_port, args.mock_attestation) == (8443, 8444, False)
    assert args.rehearsal_resolve == "", "a real relay's compose never passes a rehearsal file"
    assert (args.port, args.provision_port) == (server.RELAY_PORT, server.PROVISION_PORT)


def test_the_placeholder_digest_is_said_to_be_one():
    """Until a release puts a real digest in, the compose and the README both
    say plainly that there is no released image, and the README says that the
    only run on real TDX was a test build, not a release."""
    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    if "@sha256:" + "0" * 64 in COMPOSE:
        assert "NOT RELEASED" in COMPOSE and "placeholder" in COMPOSE
        assert "NOT RELEASED" in readme and "TEST BUILD" in readme
        assert "No release" in readme and "has been built or published" in readme
    assert "Not yet confirmed on hardware" in readme


def test_no_relay_compose_is_in_the_miners_directory():
    """Every frozen compose under deploy/dstack/ is a router miner's identity."""
    miner_dir = ROOT / "deploy" / "dstack"
    for path in sorted(miner_dir.iterdir()):
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "fugal-inference-relay" not in text and "inference.relay" not in text, path.name
    # deploy/relay/ holds only the relay's frozen composes, each a dstack
    # app-compose for the relay; the newest embeds this checkout's
    # docker-compose.yaml byte for byte, so a miner who follows the README
    # reproduces the compose hash the approved entry names.
    frozen = sorted(DEPLOY.glob("*.json"))
    assert [p.name for p in frozen] == [
        "app-compose.frozen-2026-11-29-finney.json",
        "app-compose.frozen-2026-12-01-finney.json",
        "app-compose.frozen-2026-12-15-finney.json",
        "app-compose.frozen-2026-12-29-finney.json",
    ], "a frozen relay compose arrives with a release, by the release procedure"
    for path in frozen:
        app = json.loads(path.read_bytes())
        assert app["name"] == "fugal-relay" and app["key_provider"] == "tpm"
        assert not (app["gateway_enabled"] or app["public_logs"] or app["public_sysinfo"]
                    or app["public_tcbinfo"]), path.name
        assert "fugal-inference-relay@sha256:" in app["docker_compose_file"]
    assert json.loads(frozen[-1].read_bytes())["docker_compose_file"] == COMPOSE


def test_the_released_relay_images_are_the_measured_ones():
    """Each released image's frozen compose hash and the digest it pins, as
    measured on a live TD: image 1 (inference-image-v2026.11.29, 2026-11-29),
    image 2 (inference-image-v2026.12.01, 2026-11-30), image 3 (relay
    2.0.0, 2026-12-15) and image 4 (relay 2.1.0, 2026-12-29). The checkout's
    compose is image 4's."""
    import hashlib

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    image1 = DEPLOY / "app-compose.frozen-2026-11-29-finney.json"
    assert sha(image1) == "f8338111c9ca57ae61127f9ae2258bd9b94cf99788b1522a9518da99dd4fbe5d"
    assert ("ghcr.io/fugal-ai/fugal-inference-relay@sha256:"
            "a7fda581028e39e58c9162abb6b8ecabec556c8dcea749586fc676d14ac40159"
            ) in json.loads(image1.read_bytes())["docker_compose_file"]
    image2 = DEPLOY / "app-compose.frozen-2026-12-01-finney.json"
    assert sha(image2) == "95f8572b85cfb01adb006b5244e3e79c603a36295576fc3b4327cb721eaf8aa1"
    assert ("ghcr.io/fugal-ai/fugal-inference-relay@sha256:"
            "51b413534edc5bdd58f5826a06a6af75f93d35a3a3b47c27ea360bde8377c47e"
            ) in json.loads(image2.read_bytes())["docker_compose_file"]
    # Image 3 (relay 2.0.0, built from 339d1e0, measured 2026-12-15).
    image3 = DEPLOY / "app-compose.frozen-2026-12-15-finney.json"
    assert sha(image3) == "a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018"
    assert ("ghcr.io/fugal-ai/fugal-inference-relay@sha256:"
            "08e3d9fd1726eacd7bad3d50e7f4303ef607053cd080de70aecb8900390ddd8f"
            ) in json.loads(image3.read_bytes())["docker_compose_file"]
    # Image 4 (relay 2.1.0, built from 8ed72a3, measured 2026-12-29): the
    # checkout's compose, image 3's with only the digest changed.
    image4 = DEPLOY / "app-compose.frozen-2026-12-29-finney.json"
    assert sha(image4) == "bd22606c0fd5443da3f802ed557a659bea40a73677f1980cc194dfef4e75bd0c"
    assert ("ghcr.io/fugal-ai/fugal-inference-relay@sha256:"
            "1cf684f9dba3546cf298a2147277d2dbd3e1f19c1bdd77e1d817b0a64af75950") in COMPOSE
    assert image4.read_bytes() == image3.read_bytes().replace(
        b"08e3d9fd1726eacd7bad3d50e7f4303ef607053cd080de70aecb8900390ddd8f",
        b"1cf684f9dba3546cf298a2147277d2dbd3e1f19c1bdd77e1d817b0a64af75950")
    # Image 2's upstream list had sha256 c4f2497b...d036, image 3's (relay
    # 2.0) 26a96cf2...f1b8. The checkout's list is relay 2.1's (image 4:
    # SayGM's generateContent entry, reasoning on SayGM and Venice): pinned
    # here so a change to it is a deliberate one (and a new image).
    upstreams = ROOT / "fugal_subnet" / "inference" / "relay" / "upstreams.json"
    assert sha(upstreams) == "aed8936b7b072ab5e1c2c39936475012d4ea53a4c3778afb03a575c7bb01f8f8"


def test_the_readme_documents_only_flags_the_scripts_have():
    import ast

    readme = (DEPLOY / "README.md").read_text(encoding="utf-8")
    command = re.compile(r"python\s+(scripts/[\w_]+\.py)((?:\s+\\\s*\n|[^\n`])*)")
    seen = set()
    for match in command.finditer(readme):
        target, rest = match.group(1), match.group(2)
        tree = ast.parse((ROOT / target).read_text(encoding="utf-8"))
        declared = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "add_argument"
                    for arg in node.args if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str) and arg.value.startswith("--")}
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", rest):
            assert flag in declared, f"README documents {flag} for {target}"
        seen.add(target)
    assert seen == {"scripts/inference_provision.py", "scripts/inference_miner.py"}


def test_the_entrypoint_starts_answers_health_and_stops_on_sigterm():
    """The command the image runs, as a real process, in mock mode."""
    import http.client
    import signal
    import ssl

    proc = subprocess.Popen(
        [sys.executable, "-m", "fugal_subnet.inference.relay", "--mock-attestation",
         "--bind", "127.0.0.1", "--port", "0", "--provision-port", "0"],
        cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "", "PYTHONUNBUFFERED": "1"},
        stderr=subprocess.PIPE, text=True)
    try:
        ports = None
        for line in proc.stderr:
            found = re.search(r"relay port (\d+) \(TLS\), provisioning port (\d+)", line)
            if found:
                ports = int(found.group(1)), int(found.group(2))
            if "waiting to be provisioned" in line:
                break
        assert ports, "the relay did not say where it listens"
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection("127.0.0.1", ports[0], context=ctx, timeout=10)
        conn.request("GET", "/healthz")
        reply = conn.getresponse()
        # up, and saying it has no keys yet
        assert reply.status == 503 and json.loads(reply.read())["provisioned"] is False
        conn.close()
        plain = http.client.HTTPConnection("127.0.0.1", ports[1], timeout=10)
        plain.request("GET", "/provision/status")
        assert json.loads(plain.getresponse().read()) == {"provisioned": False}
        plain.close()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stderr.close()


def test_the_image_ships_exactly_the_relay_2_providers():
    """Relay 2.0 (image 3) lists exactly OpenRouter, SayGM and Venice (owner
    decision 2026-12-14); relay 2.1 (image 4) adds SayGM's generateContent API
    as its own entry, `saygm_gemini` (owner decision 2026-12-29). Each shipped row is its reference row unchanged, so
    every rule the request-path tests hold for that row holds for the image,
    and each row's class is the supply label it gives. Adding a provider is
    copying its reference row back after its own real test: a new image and a
    new approved entry."""
    from fugal_subnet.inference.relay import upstreams
    from tests.inference_upstreams_reference import (
        R1_PROVIDERS,
        R2_PROVIDERS,
        REFERENCE_FILE,
        RELEASE_PROVIDERS,
        load_reference,
    )

    shipped_doc = json.loads(upstreams.UPSTREAMS_FILE.read_text(encoding="utf-8"))
    assert [row["provider"] for row in shipped_doc["upstreams"]] == list(RELEASE_PROVIDERS)
    assert tuple(upstreams.load()) == RELEASE_PROVIDERS == (
        "openrouter", "saygm", "saygm_gemini", "venice")
    assert set(R1_PROVIDERS) < set(R2_PROVIDERS)
    reference_doc = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    assert shipped_doc["schema"] == reference_doc["schema"]
    reference_rows = {row["provider"]: row for row in reference_doc["upstreams"]}
    for row in shipped_doc["upstreams"]:
        assert row == reference_rows[row["provider"]], row["provider"]
    # the shipped order is the reference list's order
    reference_order = [row["provider"] for row in reference_doc["upstreams"]]
    assert sorted(RELEASE_PROVIDERS, key=reference_order.index) == list(RELEASE_PROVIDERS)
    # the supply label each class gives: a marketplace is Best price, an
    # aggregator Direct only behind a miner
    assert {p: u.cls for p, u in upstreams.load().items()} == {
        "openrouter": "marketplace", "saygm": "marketplace", "saygm_gemini": "marketplace",
        "venice": "aggregator"}
    # nothing templated, no cloud token host, no logging check
    assert all(u.template is None and not u.token_host for u in upstreams.load().values())
    assert set(upstreams.load()) < set(load_reference())
