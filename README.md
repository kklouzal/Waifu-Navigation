# waifu-navigation

Navigation meshes for a walking character, on [Recast and Detour](https://github.com/recastnavigation/recastnavigation)
compiled to WebAssembly, behind a validated flat C API (`native/rn_recast.cpp`) and a TypeScript binding.

- **Tiled navmesh**: a world rectangle cut into square tiles (Detour's tiled mesh). Walkable floor pieces are
  triangle meshes with string ids; tiles are built for the floor they hold, so regions can be added and removed.
- **Obstacles by id**: oriented boxes, vertical cylinders and convex point hulls. They are not rasterised: the exact
  planar distance from every floor cell to each obstacle is computed, so obstacles block exactly their footprint
  plus the agent's radius. A change rebuilds only the tiles within its reach.
- **Any agent radius**: every query names a radius (up to `radius.max`, default 0.6 m), rounded up to a 2.5 cm class.
  Each class is its own tiled Detour mesh, built from the shared tile heightfields on first use (or `prepare`).
- **Ignore one obstacle per query**: floor kept out only by one obstacle is marked with it, so a query can plan
  up to that obstacle's edge (walking up to a seat) while every other obstacle still keeps its clearance.
- **Queries**: nearest walkable point (batched), path (A* with string pulling), reachability, polyline raycast,
  seeded random reachable points, distance to the nearest wall or obstacle (batched), and whether an upright
  box stands on walkable floor clear of obstacles.

## Usage

```ts
import { floorRect, loadNavigationEngine } from "waifu-navigation";

const engine = await loadNavigationEngine({ wasm: () => fetch(recastWasmUrl) }); // wasm/recast.wasm via your bundler
const nav = engine.createNavMesh({ world: { min: [-16, -16], max: [16, 16] } });
const floor = floorRect(-6, -4, 6, 8, 0);
nav.setFloor("room", floor.vertices, floor.indices);
nav.setObstacle("bench", [{ kind: "box", center: [0, 0.25, 1], half: [0.9, 0.25, 0.3] }]);

const path = nav.findPath([0, 0, -2], [0, 0, 3], { radius: 0.24 }); // { status, points, length }
const stand = nav.findPath([0, 0, -2], [0, 0, 0.6], { radius: 0.24, ignore: "bench" }); // up to the bench
const click = nav.nearest([2, 0, 2], { radius: 0.24 });                // { point, distance, over } | null
const clear = nav.raycast([0, 0, -2, 1, 0, 0, 2, 0, 2], { radius: 0.24 });
nav.prepare(0.3); // build a radius class ahead of its first query (e.g. after the agent was resized)
```

Path status: `success` when the target lies over the walkable mesh for that radius and is reached, `partial`
when the path ends at the reachable point nearest the target, `failed` when there is no walkable mesh near the
start. Points are world-space, Y up.

## Accuracy

- Clearance: polygons keep `radius` plus a margin of `cellSize * (0.75 + edgeMaxError)` (8.75 cm at the defaults)
  from obstacles and floor edges, which covers the cell and contour simplification error. Measured on synthetic
  rooms (480 paths per configuration against exact geometry): no path came closer than its radius.
- Radius classes are 2.5 cm apart (rounded up), so clearance is conservative by at most that.
- Floor edges are located conservatively: Recast's ledge filter drops the floor's rim cells, so an edge reads up
  to two cells inside the true edge, never more than three quarters of a cell outside.
- Path length: within 0-2% (mean) of a 2.5 cm-cell reference mesh at the default 5 cm cells.
- `wallDistance` reports floor edges up to `wallReach` (radius.max plus the margin) away; a farther edge reads as
  `wallReach`. Obstacle distances are exact.

## Performance

One module, `wasm/recast.wasm` (169 KB, 73 KB gzip). Measured in Node 24 (V8) on a loaded 8-core host:
load 18 ms; queries 2-11 µs p50 (path 10 µs, nearest 2-5 µs, 5-point raycast 3-5 µs, wall distance 2 µs, box 2-3
µs); first build of a 12 x 12.7 m room with 8 obstacles 100 ms (25 tiles) and of a 4.3 m disc 33 ms (9 tiles);
rebuild after an obstacle appears or disappears 7-12 ms (the tiles within its reach). Tile size 64 cells (3.2 m)
was chosen by these measurements: 0.8 and 1.6 m tiles cost more in borders, 6.4 m tiles and a single tile
rebuild more per change (15 and 25 ms); path quality was the same.

## Design notes

- The radius-class design was measured against one mesh holding every radius as clearance bands (Recast areas):
  the bands multiplied polygons 5-20x, builds took 30-600 ms and paths were 2-5% longer, so it was dropped.
- DetourTileCache does not fit: its obstacles are null areas (no per-query ignore), boxes turn about Y only, and
  the radius is baked into its layers. Per-tile rebuilds give the incremental updates instead. DetourCrowd is not
  included (single agent); it is a future option for several agents.
- Upstream limitation: a Detour raycast lying exactly on a tile border line reports a false hit at tile corners.
  `raycast` casts such a segment 0.1 mm to the positive side of the border. Points on a polygon edge count as on
  the mesh (Detour's inside test is strict), as does any point within 1 mm of it. Detour casts only from a polygon
  the segment crosses, so a segment starting that close outside its nearest polygon is cast from the admitted
  polygon within 1 mm on the same floor (within the climb) that it crosses; if none does, it leaves the mesh at
  its start (a hit at t = 0).

## WASM boundary

Recast and Detour do not validate their input. The shim validates everything before it changes anything:
non-finite numbers, coordinates beyond 1e5, non-positive sizes, non-unit quaternions (normalised within 1e-2),
malformed shape records, index ranges, counts and handles. Rejections throw `NavigationInputError` (with the
operation and a code); nothing is left half-changed. Limits (`NAVIGATION_LIMITS`): 32 navmeshes per engine, 1024
tiles per world, 64 floor pieces, 63 obstacles of up to 32 shapes (hulls of up to 64 points), 2^18 floor vertices
and triangles per piece, 2^22 cells per padded tile, 65536 points per batch, 1024 path points, agent headroom of
at most 255 cell heights (Recast's compact spans hold 8-bit clearances). Memory is the WASM
heap's high-water mark (`engine.memoryBytes`); creating and disposing navmeshes keeps it flat (tested over 1000
cycles). A failed instantiation rejects `loadNavigationEngine`.

## Building

The committed module is `wasm/recast.wasm` with its loader `wasm/recast.mjs` and `wasm/SHA256SUMS`. To rebuild:

```sh
git submodule update --init
EMSDK=/path/to/emsdk npm run build:wasm   # emsdk 7.0.4; rewrites wasm/ and SHA256SUMS; output is deterministic
npm run build                             # TypeScript -> dist/
npm test                                  # checksums + tests (Node 22+)
```

Flags: `-O3 -ffp-contract=off -fno-exceptions -fno-rtti -DRC_DISABLE_ASSERTS -DDT_VIRTUAL_QUERYFILTER`. Measured
alternatives (interleaved runs): a `-msimd128` build was no faster (Recast and Detour are scalar code) with
identical output, `-Os` was slower (rebuild 21-23 vs 17 ms, path 8.1-8.5 vs 7.3 µs), and `-O2` and `-O3 -flto` gave
mixed results (better on some measures, worse on others, on a loaded host), so `-O3` stays. Every variant produced
byte-identical paths and polygons. `DEBUG=1 npm run build:wasm` also writes an
assertion build (`wasm/recast.debug.mjs`, not committed).

Recast/Detour is pinned as a git submodule at commit 9f4ce64458 (February 2026), not the v1.6.0 tag (2023): the
library fixes since include the raycast exit on a full path buffer, the poly-ref bit overflow guard, more robust
detail-mesh edges, invalid spans ignored, and a large-mesh detail crash fix. Upstream source is not modified.
Upstream defect worked around: `detailSampleDist = 0` (documented as "no sampling") makes the detail build loop
until memory runs out, so the shim requires at least one cell.

## Licence

MIT (`LICENSE`). Recast and Detour are under the zlib licence, Copyright (c) 2009 Mikko Mononen; the Emscripten
runtime and its musl-based C library are MIT (`THIRD_PARTY_NOTICES.md`).
