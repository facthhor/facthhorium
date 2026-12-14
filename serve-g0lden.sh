#!/usr/bin/env sh
# g0lden (named Facthhorium until v0.6.2): the same launcher under its new name.
set -eu
exec "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/serve-facthhorium.sh" "$@"
