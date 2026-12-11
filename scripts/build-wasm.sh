#!/usr/bin/env bash
# Builds the Recast/Detour WASM module from the pinned submodule and native/rn_recast.cpp, then writes
# wasm/SHA256SUMS. Requires Emscripten (emcc) at the pinned version on PATH, or EMSDK set to an
# emsdk checkout. Output is deterministic for a given emcc version and sources.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EMCC_VERSION="7.0.4"
if [ -n "${EMSDK:-}" ] && ! command -v emcc >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1
fi
command -v emcc >/dev/null || { echo "emcc not found: install emsdk $EMCC_VERSION and set EMSDK" >&2; exit 1; }
FOUND="$(emcc --version | head -1 | sed -E 's/.* ([0-9]+\.[0-9]+\.[0-9]+) .*/\1/')"
[ "$FOUND" = "$EMCC_VERSION" ] || { echo "emcc $FOUND found; the pinned version is $EMCC_VERSION" >&2; exit 1; }
RN="$ROOT/third_party/recastnavigation"
[ -f "$RN/Recast/Include/Recast.h" ] || { echo "recastnavigation submodule missing: git submodule update --init" >&2; exit 1; }
OUT="${OUT:-$ROOT/wasm}"
mkdir -p "$OUT"
EXPORTS="_malloc,_free,_rn_create,_rn_destroy,_rn_set_floor,_rn_set_obstacle,_rn_remove_obstacle,_rn_remove_floor,_rn_build,\
_rn_nearest,_rn_find_path,_rn_raycast,_rn_random,_rn_wall_distance,_rn_box_clear,_rn_export"
SOURCES=("$RN"/Recast/Source/*.cpp "$RN"/Detour/Source/*.cpp "$ROOT/native/rn_recast.cpp")
# em++: C++ sources (links the C++ ABI runtime Detour's static locals need).
# -ffp-contract=off: no fused multiply-add, so the SIMD and scalar modules compute identical floats.
# DT_VIRTUAL_QUERYFILTER: upstream's switch for a derived query filter (the shim's clearance filter).
# RC_DISABLE_ASSERTS: upstream's release switch (the shim validates every input instead).
read -r -a OPT <<< "${OPT_FLAGS:--O3}"
COMMON=("${OPT[@]}" -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti -DNDEBUG -DRC_DISABLE_ASSERTS -DDT_VIRTUAL_QUERYFILTER
  -I"$RN/Recast/Include" -I"$RN/Detour/Include" -ffile-prefix-map="$ROOT=."
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=16MB -sMAXIMUM_MEMORY=1GB
  -sABORTING_MALLOC=0 -sEXPORTED_FUNCTIONS="$EXPORTS" "-sEXPORTED_RUNTIME_METHODS=HEAPF32,HEAP32" -sFILESYSTEM=0 -sASSERTIONS=0)
# One module, -O3, no -msimd128: measured, the SIMD build was no faster (Recast and Detour are scalar code;
# rebuild 17.6 vs 17.0 ms, path query 7.4 vs 7.3 us, identical output) and -Os was slower (rebuild 21 ms,
# path 8.1 us). The loader is given the module's bytes (instantiateWasm), so its default file name is unused.
em++ "${COMMON[@]}" "${SOURCES[@]}" -o "$OUT/recast.mjs"
if [ "${DEBUG:-0}" = 1 ]; then
  # Assertion build (upstream asserts and Emscripten checks on) for diagnosing invalid input; not committed.
  em++ -O1 -g -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti -DDT_VIRTUAL_QUERYFILTER -I"$RN/Recast/Include" -I"$RN/Detour/Include" \
    "${SOURCES[@]}" -o "$OUT/recast.debug.mjs" -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,node -sALLOW_MEMORY_GROWTH=1 \
    -sABORTING_MALLOC=0 -sEXPORTED_FUNCTIONS="$EXPORTS" -sEXPORTED_RUNTIME_METHODS=HEAPF32,HEAP32 -sFILESYSTEM=0 -sASSERTIONS=2
fi
(cd "$OUT" && sha256sum recast.mjs recast.wasm > SHA256SUMS)
ls -l "$OUT"
