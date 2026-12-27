#!/usr/bin/env bash
#
# Every job of .github/workflows/ci.yml, run on this machine against a clean checkout of one
# commit, with a report file. For when the workflow cannot run (no Actions minutes, an
# outage): the report stands in for the required checks, and says which job did what.
#
#   ci.yml job          here
#   tests               scripts/gate.sh test: the whole suite in one run (CI's four shards)
#   checks              the same gate.sh run: every `uv run` line of the checks job, read out
#                       of ci.yml
#   capacity            inside gate.sh test (pytest -m capacity, one at a time)
#   quality             scripts/gate.sh quality
#   tee-verifier        scripts/gate.sh tee
#   success-contract    scripts/gate.sh success, then the backbone steps written out below
#                       (CI's exact commands; the 1.2 GB backbone is fetched once into the
#                       clean checkout, as CI does)
#   container           docker build --tag fugal-subnet:ci . and the two --help smoke runs
#   matrix              tests + checks per Python version in --python (default 3.11,3.12),
#                       each in its own environment
#
# --release adds the release gate: scripts/check_safety_invariants.py --release (a live
# compose no frozen app-compose embeds, or a compiled activation block with no frozen compose
# carrying it, fails instead of warning). Run it on the commit that carries the frozen
# composes.
#
# Usage:
#   scripts/ci_local.sh [REF] [--python 3.11,3.12] [--release] [--report FILE]
#                       [--only JOBS | --skip JOBS] [--workers N]
#
# JOBS is a comma list of: tests, quality, tee, success, success-backbone, container
# (default: all of them). --only reruns one failed job; a report from it is not a full run.
#
# REF defaults to HEAD. Environments live under $FUGAL_CI_VENVS (default ~/.venvs/fugal-ci),
# one per Python version; nothing is installed into the checkout you run this from.
# Exit 0 only when every selected job passed.
set -uo pipefail

REF="HEAD" PYS="3.11,3.12" RELEASE=0 REPORT="" SKIP="" ONLY="" WORKERS="${GATE_WORKERS:-4}"
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PYS="$2"; shift ;;
    --release) RELEASE=1 ;;
    --report) REPORT="$2"; shift ;;
    --skip) SKIP="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --workers) WORKERS="$2"; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) REF="$1" ;;
  esac
  shift
done
skipped() {
  if [ -n "$ONLY" ]; then case ",$ONLY," in *",$1,"*) return 1 ;; *) return 0 ;; esac; fi
  case ",$SKIP," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SHA="$(git -C "$REPO" rev-parse --verify "$REF^{commit}")" || { echo "no commit $REF" >&2; exit 2; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REPORT="${REPORT:-$HOME/fugal-release/ci-local-${SHA:0:12}-$STAMP.txt}"
mkdir -p "$(dirname "$REPORT")"
LOGDIR="${REPORT%.txt}.logs"
mkdir -p "$LOGDIR"
VENVS="${FUGAL_CI_VENVS:-$HOME/.venvs/fugal-ci}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fugal-ci-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SRC="$WORK/subnet"
FAILED=0

git clone --quiet --no-hardlinks "$REPO" "$SRC"
git -C "$SRC" checkout --quiet --detach "$SHA"
cd "$SRC" || exit 1

{
  echo "Local CI for fugal-subnet ${SHA} ($(git log -1 --format=%s "$SHA"))"
  echo "started $STAMP on $(uname -sm), $(nproc) CPUs; Python matrix: $PYS; workers: $WORKERS"
  [ -z "$ONLY$SKIP" ] || echo "PARTIAL RUN: only '${ONLY:-all}', skipped '${SKIP:-none}'"
  echo "jobs as in .github/workflows/ci.yml; full output per job in $LOGDIR"
  echo
} > "$REPORT"

job() {               # job <name> <command...>: run, log, one report line
  local name="$1"; shift
  local log="$LOGDIR/$name.log" start rc
  start=$(date +%s)
  "$@" > "$log" 2>&1; rc=$?
  local took=$(( $(date +%s) - start ))
  if [ $rc -eq 0 ]; then
    printf 'PASS      %-34s %5ss\n' "$name" "$took" >> "$REPORT"
  else
    printf 'FAIL(%d)  %-34s %5ss\n' "$rc" "$name" "$took" >> "$REPORT"
    grep -E '^(FAIL|PASS)' "$log" | sed 's/^/          /' >> "$REPORT"
    FAILED=1
  fi
  echo "$(tail -n 1 "$REPORT")"
}

export PYTHONUTF8=1
export FUGAL_SKIP_BENCHMARKS=mmlu,math,gsm8k,humaneval,livecode,gpqa,ifeval,aime
export GATE_WORKERS="$WORKERS"

first=1
IFS=, read -ra VERSIONS <<< "$PYS"
for v in "${VERSIONS[@]}"; do
  export UV_PYTHON="$v" UV_PROJECT_ENVIRONMENT="$VENVS/py$v"
  # PYTHONPATH as CI has it: the checkout, not some other tree's package.
  export PYTHONPATH="$SRC"
  skipped tests || job "py$v-tests+checks" scripts/gate.sh test
  if [ $first = 1 ]; then
    # Jobs CI runs on one Python (3.12 there; the first version here).
    skipped quality || job "py$v-quality" scripts/gate.sh quality
    skipped tee || job "py$v-tee-verifier" scripts/gate.sh tee
    skipped success || job "py$v-success-cheap" scripts/gate.sh success
    if [ "$RELEASE" = 1 ]; then
      job "py$v-safety-invariants-release" uv run python scripts/check_safety_invariants.py --release
    fi
    first=0
  fi
done

if ! skipped success-backbone; then
  # ci.yml's success-contract job, its commands as written there, from a parent directory
  # holding the checkout as subnet/ (CI checks out with path: subnet).
  success_backbone() (       # a subshell: set -e stays inside
    set -e
    cd "$WORK"
    python3 -m venv "$WORK/sc-venv"
    # shellcheck disable=SC1091
    . "$WORK/sc-venv/bin/activate"
    python subnet/scripts/check_success_vendor.py --materialize-core
    pip install -q numpy
    python subnet/scripts/check_success_fixtures.py
    pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    pip install -q transformers huggingface_hub httpx
    python subnet/tests/core_snapshot/scripts/fetch_backbone.py
    python subnet/tests/core_snapshot/verify/verify_success_contract.py --subnet subnet \
      --backbone subnet/tests/core_snapshot/artifacts/Qwen3-0.6B \
      --head subnet/tests/fixtures/success_bundle/head.npz \
      --prices subnet/tests/fixtures/success_bundle/prices.json
    python subnet/scripts/check_success_embeddings.py \
      --core subnet/tests/core_snapshot \
      --backbone subnet/tests/core_snapshot/artifacts/Qwen3-0.6B
  )
  job "success-contract" success_backbone
fi

if ! skipped container; then
  container() (
    set -e
    docker build --tag fugal-subnet:ci .
    docker image ls fugal-subnet:ci
    docker run --rm fugal-subnet:ci -m neurons.validator --help
    docker run --rm fugal-subnet:ci -m neurons.miner --help
  )
  job "container" container
fi

{
  echo
  if [ $FAILED -eq 0 ]; then echo "LOCAL CI GREEN for $SHA"; else echo "LOCAL CI RED for $SHA"; fi
  echo "finished $(date -u +%Y%m%dT%H%M%SZ)"
} >> "$REPORT"
echo "report: $REPORT"
exit $FAILED
