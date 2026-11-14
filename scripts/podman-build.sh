#!/usr/bin/env bash
# Build the NAM module in rootless podman without running repo code on the
# host. The repo (with submodules already fetched) is copied to a work dir,
# made world-readable (a 077 umask would otherwise ship owner-only files),
# and built there with --network=none. build.sh itself checks the exports.
#
# Usage: scripts/podman-build.sh
# Output: $WORK/dist/nam-module.tar.gz

set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/schwung-nam-podman-build}"
IMAGE=schwung-nam-builder

mkdir -p "$WORK"
rsync -a --delete --exclude /build/ --exclude /dist/ "$SRC/" "$WORK/"
chmod -R go+rX "$WORK"

podman build -t "$IMAGE" -f "$SRC/scripts/Dockerfile" "$SRC/scripts"

podman run --rm --network=none --userns=keep-id \
  -v "$WORK:/build:Z" -w /build "$IMAGE" ./scripts/build.sh

tar=$WORK/dist/nam-module.tar.gz
unreadable=$(tar -tzvf "$tar" | awk 'substr($1,1,1) != "l" && substr($1,8,1) != "r"')
if [ -n "$unreadable" ]; then
  echo "$tar has entries others can't read:" >&2
  echo "$unreadable" | head >&2
  exit 1
fi
sha256sum "$tar"
