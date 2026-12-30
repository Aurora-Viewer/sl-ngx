#!/usr/bin/env bash
# The library must export Streamline's sl* entry points and nothing else.
set -euo pipefail
lib=${1:-libsl_ngx.so}
bad=$(nm -D --defined-only "$lib" | awk '{print $3}' | grep -v '^sl' || true)
if [[ -n $bad ]]; then
    echo "exports beyond sl*:"; echo "$bad"; exit 1
fi
# exports.def names the same ones for the Windows build
diff <(nm -D --defined-only "$lib" | awk '{print $3}' | grep '^sl' | sort) <(sed '1,/^EXPORTS/d; s/^ *//' "$(dirname "$0")/../exports.def" | sort)
echo "exports: $(nm -D --defined-only "$lib" | awk '{print $3}' | grep -c '^sl') sl* symbols, nothing else"
