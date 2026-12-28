"""The local stand-ins for the GitHub workflows (scripts/release_local.sh, scripts/ci_local.sh)
stay in step with the workflows they reproduce: a workflow step changed without its local
twin fails here."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / ".github" / "workflows"


def _steps(workflow: str, job: str) -> list[str]:
    doc = yaml.safe_load((WF / workflow).read_text(encoding="utf-8"))
    return [line.strip() for s in doc["jobs"][job]["steps"] if s.get("run")
            for line in s["run"].strip().splitlines()]


def test_release_local_runs_image_yml_freeze_lines_verbatim():
    local = (ROOT / "scripts" / "release_local.sh").read_text(encoding="utf-8")
    lines = _steps("image.yml", "build-push")
    freeze = [ln for ln in lines if ln.startswith(("sed ", "printf ", "sha256sum "))]
    assert len(freeze) == 4
    for ln in freeze:
        assert ln in local, ln
    for needle in ("docker build --tag", "docker push", "{{index .RepoDigests 0}}",
                   "scripts/publish_approved_entry.py --digest", "--password-stdin",
                   "gh release create", "--draft"):
        assert needle in local, needle
    assert "gh auth token | docker login ghcr.io" in local


def test_release_local_dry_run_never_logs_in_pushes_or_releases():
    """Every login, push and release command sits directly in an `if [ "$DRY" = 0 ]` block
    (the first line above it with less indentation opens that block)."""
    lines = (ROOT / "scripts" / "release_local.sh").read_text(encoding="utf-8").splitlines()
    found = 0
    for i, line in enumerate(lines):
        if not line.strip().startswith(("docker push", "gh release create", "gh auth token")):
            continue
        found += 1
        indent = len(line) - len(line.lstrip())
        opener = next(ln for ln in reversed(lines[:i])
                      if ln.strip() and len(ln) - len(ln.lstrip()) < indent)
        assert opener.strip() == 'if [ "$DRY" = 0 ]; then', (line, opener)
    assert found == 3


def test_ci_local_names_every_ci_job():
    local = (ROOT / "scripts" / "ci_local.sh").read_text(encoding="utf-8")
    jobs = yaml.safe_load((WF / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    for job in set(jobs) - {"changes", "test"}:    # the classifier and the required-check rollup
        assert f"#   {job}" in local, job


def test_ci_local_runs_the_success_contract_commands_as_written():
    local = (ROOT / "scripts" / "ci_local.sh").read_text(encoding="utf-8")
    for ln in _steps("ci.yml", "success-contract"):
        if ln.startswith("python "):
            assert ln.split(" \\")[0] in local, ln
