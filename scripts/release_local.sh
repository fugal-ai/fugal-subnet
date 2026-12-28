#!/usr/bin/env bash
#
# The miner image release, run on the operator's machine: .github/workflows/image.yml step
# for step, for when the workflow cannot run (no Actions minutes, an outage). Same inputs,
# same commands, same outputs; the pushed digest is what validators approve, wherever the
# build ran.
#
#   image.yml step                         here
#   checkout of the build tag              a fresh clone of the tag's commit (nothing untracked)
#   docker login ghcr.io                   `gh auth token | docker login ... --password-stdin`
#   docker build --tag IMAGE:TAG .         the same line, in the clean clone
#   docker push, RepoDigests[0]            the same, then the registry is read back
#                                          anonymously: the digest must be public and equal
#   freeze (sed image: -> digest)          the same two sed lines, out/IMAGE_DIGEST, out/SHA256SUMS
#   release notes skeleton                 scripts/publish_approved_entry.py, the same arguments
#   gh release create --draft              the same, plus --verify-tag (the tag must already be
#                                          on GitHub at the same commit: gh never creates it)
#
# What comes after is unchanged and printed at the end: `scripts/release.py freeze` with the
# digest (dstack-cloud prepare, the frozen app-compose.json files), the live TD measurement,
# the second person's recomputation, signing image-v<date> and publishing
# (docs/APPROVED_ENTRY_ROTATION.md, "Publishing").
#
# Usage:
#   scripts/release_local.sh build-v<date> [--dry-run [--ref REF]] [--out DIR] [--allow-no-v6]
#
#   --dry-run        build and freeze, but no login, no push and no release. The digest is
#                    the local image's (with the containerd image store this is the digest a
#                    push would publish); it is marked as not pushed everywhere it appears.
#   --out DIR        where the outputs are kept (default: ~/fugal-release/<tag>, outside the
#                    repository).
#   --ref REF        with --dry-run only: build this commit instead of the tag's (to warm the
#                    layer cache or rehearse before the build tag exists).
#   --allow-no-v6    build a compose without FUGAL_V6_ACTIVATION_BLOCK or the trainer service
#                    (a protocol v6 release refuses that by default: validators would not
#                    approve it for v6 epochs, fugal_subnet/validator_setup.before_v6_only).
#
# BUILD_ATTEMPTS (default 3): how many times docker build is run before giving up.
# Never prints a token: the registry login reads it from `gh auth token` on a pipe.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-2}"; }

TAG="" DRY=0 REF="" OUT="" ALLOW_NO_V6=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --out) OUT="$2"; shift ;;
    --ref) REF="$2"; shift ;;
    --allow-no-v6) ALLOW_NO_V6=1 ;;
    -h|--help) usage 0 ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) [ -z "$TAG" ] || { echo "one tag only" >&2; usage; }; TAG="$1" ;;
  esac
  shift
done
[ -n "$TAG" ] || usage
case "$TAG" in build-v*) ;; *) echo "the tag is a BUILD tag, build-v<date> (image.yml's trigger)" >&2; exit 2 ;; esac

REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "$REF" ]; then
  [ "$DRY" = 1 ] || { echo "--ref is for --dry-run only: a release builds its tag" >&2; exit 2; }
  SHA="$(git -C "$REPO" rev-parse --verify "$REF^{commit}")"
else
  SHA="$(git -C "$REPO" rev-parse --verify "$TAG^{commit}")" \
    || { echo "no tag $TAG in this repository" >&2; exit 2; }
fi
OWNER="fugal-ai"
IMAGE="ghcr.io/${OWNER,,}/fugal-miner"
DATE_TAG="${TAG#build-v}"; DATE_TAG="${DATE_TAG//./-}"
OUT="${OUT:-$HOME/fugal-release/$TAG}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fugal-release-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SRC="$WORK/src"
# A Python with the project's dependencies (publish_approved_entry.py imports the package).
PY="${PYTHON:-${UV_PROJECT_ENVIRONMENT:+$UV_PROJECT_ENVIRONMENT/bin/python}}"
PY="${PY:-python3}"

say() { printf '\n== %s\n' "$*"; }

say "Clean checkout of $TAG ($SHA)"
git clone --quiet --no-hardlinks "$REPO" "$SRC"
git -C "$SRC" checkout --quiet --detach "$SHA"
# What actions/checkout leaves behind: origin is the public repository. The build records
# the checkout's git origin in the image's provenance; a local path must never be in it.
git -C "$SRC" remote set-url origin "https://github.com/$OWNER/fugal-subnet.git"
[ -z "$(git -C "$SRC" status --porcelain)" ] || { echo "checkout is not clean" >&2; exit 1; }

if [ "$ALLOW_NO_V6" = 0 ]; then
  for c in docker-compose.yaml docker-compose.test.yaml; do
    "$PY" - "$SRC/deploy/dstack/$c" "$SRC" <<'PY' || { echo "refusing: see above (--allow-no-v6 to build anyway)" >&2; exit 1; }
import sys
sys.path.insert(0, sys.argv[2])
from fugal_subnet import validator_setup as vs
text = open(sys.argv[1], encoding="utf-8").read()
env = vs.compose_environment(text)
problems = []
if not env.get(vs.V6_COMPOSE_VARIABLE, "").isdigit():
    problems.append(f"no {vs.V6_COMPOSE_VARIABLE}")
if vs.V6_TRAINER_SERVICE not in vs.compose_services(text):
    problems.append(f"no {vs.V6_TRAINER_SERVICE} service")
if problems:
    sys.exit(f"{sys.argv[1].rsplit('/', 1)[-1]}: " + ", ".join(problems))
PY
  done
fi

if [ "$DRY" = 0 ]; then
  say "Log in to ghcr.io"
  command -v gh >/dev/null || { echo "gh is required" >&2; exit 1; }
  # image.yml runs because the build tag reached GitHub; the same holds here, checked before
  # anything is built or pushed. An annotated tag lists the commit as ^{}.
  REMOTE_SHA=$(git -C "$REPO" ls-remote origin "refs/tags/$TAG^{}" | awk '{print $1}')
  [ -n "$REMOTE_SHA" ] || REMOTE_SHA=$(git -C "$REPO" ls-remote origin "refs/tags/$TAG" | awk '{print $1}')
  [ "$REMOTE_SHA" = "$SHA" ] || { echo "tag $TAG is not on GitHub at $SHA (found '${REMOTE_SHA:-none}'): push the build tag first" >&2; exit 1; }
  GH_USER="$(gh api user -q .login)"
  gh auth token | docker login ghcr.io -u "$GH_USER" --password-stdin >/dev/null
  echo "logged in as $GH_USER"
fi

say "Build $IMAGE:$TAG"
START=$(date +%s)
# The same command again on failure (a dependency download that times out on a slow link
# fails the whole layer; completed layers are cached, so a retry resumes after them).
for attempt in $(seq 1 "${BUILD_ATTEMPTS:-3}"); do
  if (cd "$SRC" && docker build --tag "$IMAGE:$TAG" .); then break; fi
  [ "$attempt" -lt "${BUILD_ATTEMPTS:-3}" ] || { echo "docker build failed $attempt times" >&2; exit 1; }
  echo "docker build failed (attempt $attempt); retrying" >&2
done
BUILD_S=$(( $(date +%s) - START ))
echo "built in ${BUILD_S}s"

if [ "$DRY" = 0 ]; then
  say "Push and record the digest"
  docker push "$IMAGE:$TAG"
  DIGEST=$(docker inspect --format='{{index .RepoDigests 0}}' "$IMAGE:$TAG")
  echo "pushed $DIGEST"
  # Read it back as a validator would: anonymously. A private package or a different
  # digest stops here, before anything names it.
  TOKEN_JSON=$(curl -fsS "https://ghcr.io/token?scope=repository:${OWNER,,}/fugal-miner:pull")
  ANON=$(printf '%s' "$TOKEN_JSON" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["token"])')
  REMOTE=$(curl -fsS -o /dev/null -D - -H "Authorization: Bearer $ANON" \
    -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json" \
    "https://ghcr.io/v2/${OWNER,,}/fugal-miner/manifests/$TAG" | tr -d '\r' \
    | awk -F': ' 'tolower($1)=="docker-content-digest"{print $2}')
  unset ANON TOKEN_JSON
  [ "$IMAGE@$REMOTE" = "$DIGEST" ] || { echo "registry serves $REMOTE anonymously, not ${DIGEST#*@}" >&2; exit 1; }
  echo "public pull by digest: ok"
else
  say "Dry run: not pushed"
  DIGEST="$IMAGE@$(docker inspect --format='{{.Id}}' "$IMAGE:$TAG")"
  echo "local image digest (NOT PUSHED): $DIGEST"
fi

say "Freeze the compose for this digest"
cd "$SRC"
mkdir -p out
# Mainnet compose (finney/70) and its testnet twin (test/552): one digest, two compose
# hashes, one approved entry per network. Exactly image.yml's lines.
sed "s#image: .*#image: $DIGEST#" deploy/dstack/docker-compose.yaml > out/docker-compose.yaml
sed "s#image: .*#image: $DIGEST#" deploy/dstack/docker-compose.test.yaml > out/docker-compose.test.yaml
printf '%s\n' "$DIGEST" > out/IMAGE_DIGEST
sha256sum out/docker-compose.yaml out/docker-compose.test.yaml out/IMAGE_DIGEST > out/SHA256SUMS
cat out/SHA256SUMS

say "Release notes skeleton"
PYTHONPATH="$SRC" "$PY" scripts/publish_approved_entry.py --digest "$DIGEST" --commit "$SHA" \
  --compose out/docker-compose.yaml --tag "$TAG" > out/RELEASE_NOTES.md
cat out/RELEASE_NOTES.md

say "Draft release"
NOTES_ARGS=(--draft --title "Miner image $TAG" --notes-file out/RELEASE_NOTES.md
            out/docker-compose.yaml out/docker-compose.test.yaml out/IMAGE_DIGEST out/SHA256SUMS)
if [ "$DRY" = 0 ]; then
  gh release create "$TAG" --verify-tag "${NOTES_ARGS[@]}"
else
  echo "dry run: would run: gh release create $TAG --verify-tag ${NOTES_ARGS[*]}"
fi

cp out/* "$OUT/"
{
  echo "tag            $TAG"
  echo "commit         $SHA"
  echo "digest         $DIGEST$([ "$DRY" = 1 ] && echo '   (DRY RUN: not pushed)')"
  echo "build seconds  $BUILD_S"
  echo "created        $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/LOCAL_RELEASE.txt"
say "Done: $OUT"
cat "$OUT/LOCAL_RELEASE.txt"
echo
echo "Next: freeze both composes for this digest (local files, dstack-cloud prepare):"
echo "  uv run python scripts/release.py freeze --digest ${DIGEST} --tag ${DATE_TAG} \\"
echo "      --app-dir finney=<dir> --app-dir test=<dir> --apply"
echo "then measure the base on a live TD before publishing any entry (docs/APPROVED_ENTRY_ROTATION.md)."
