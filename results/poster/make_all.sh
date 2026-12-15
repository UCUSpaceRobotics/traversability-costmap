#!/usr/bin/env bash
# Rebuild every poster figure. Run from anywhere; ~2 min. One GPU job only (step 1, ~10 s).
# Change the accent colour in style.py (ACCENT) and re-run this to recolour everything.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/../.venv/bin/python"
(cd "$REPO/wayfaster" && "$PY" "$HERE/poster_maps.py")      # GPU: costmaps of frames 1329, 119 -> cache/
(cd "$REPO" && "$PY" "$HERE/repeat_pairs.py")                # CPU: label series + repeat pairs -> cache/
(cd "$REPO" && "$PY" "$HERE/check_palette.py")
for f in "$HERE"/fig*.py; do (cd "$REPO" && "$PY" "$f"); done
(cd "$REPO/wayfaster" && "$PY" "$HERE/big_numbers.py" > /dev/null)
echo "figures in $HERE/figures, numbers in $HERE/big_numbers.md"
