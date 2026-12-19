import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  floorDisc,
  floorRect,
  loadNavigationEngine,
  NAVIGATION_LIMITS,
  NavigationInputError,
  type NavigationEngine,
  type NavMesh,
  type NavMeshConfig,
  type Vec3
} from "../src/index.js";

const wasm = () => readFile(new URL("../wasm/recast.wasm", import.meta.url));
let shared: Promise<NavigationEngine> | null = null;
function engine(): Promise<NavigationEngine> {
  return (shared ??= loadNavigationEngine({ wasm }));
}

/** A 6 x 6 m room (x, z in [-3, 3]) at floor height 0 with a bench-sized box obstacle across the middle. */
const BENCH = { center: [0, 0.25, 0] as Vec3, half: [1.5, 0.25, 0.3] as Vec3 };
function room(e: NavigationEngine, config: NavMeshConfig = {}, withBench = true): NavMesh {
  const nav = e.createNavMesh(config);
  const floor = floorRect(-3, -3, 3, 3, 0);
  nav.setFloor("floor", floor.vertices, floor.indices);
  if (withBench) nav.setObstacle("bench", [{ kind: "box", center: BENCH.center, half: BENCH.half }]);
  return nav;
}

/** Exact planar clearance in the room: walls and the bench box (axis-aligned). */
function clearance(x: number, z: number, bench = true): number {
  let d = Math.min(x + 3, 3 - x, z + 3, 3 - z);
  if (bench) {
    const qx = Math.max(Math.abs(x - BENCH.center[0]) - BENCH.half[0], 0);
    const qz = Math.max(Math.abs(z - BENCH.center[2]) - BENCH.half[2], 0);
    d = Math.min(d, Math.hypot(qx, qz));
  }
  return d;
}

/**
 * Shortest route from (0, -2) to (0, 2) around the bench end inflated by rho: tangent to the corner circle,
 * arc, along the end face, arc, tangent.
 */
function aroundBench(rho: number): number {
  const dx = -BENCH.half[0], dz = -2 + BENCH.half[2];
  const d = Math.hypot(dx, dz);
  const arc = Math.abs(Math.atan2(dz, dx)) - Math.acos(rho / d);
  return 2 * (Math.sqrt(d * d - rho * rho) + rho * arc) + 2 * BENCH.half[2];
}

/** Minimum clearance along a polyline (xyz), sampled every 2 cm. */
function pathClearance(points: Float32Array, bench = true): number {
  let min = Infinity;
  for (let i = 3; i < points.length; i += 3) {
    const ax = points[i - 3]!, az = points[i - 1]!, bx = points[i]!, bz = points[i + 2]!;
    const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, bz - az) / 0.02));
    for (let k = 0; k <= n; k++) min = Math.min(min, clearance(ax + ((bx - ax) * k) / n, az + ((bz - az) * k) / n, bench));
  }
  return min;
}

function rejects(fn: () => unknown, code: number): void {
  assert.throws(fn, (error: unknown) => error instanceof NavigationInputError && error.code === code);
}

test("path around an obstacle keeps the agent radius from walls and obstacle, for several radii", async () => {
  const nav = room(await engine());
  for (const radius of [0.1, 0.25, 0.4]) {
    const path = nav.findPath([0, 0, -2], [0, 0, 2], { radius });
    assert.equal(path.status, "success");
    assert.ok(path.points.length >= 9, "goes around the bench (at least one corner)");
    assert.ok(pathClearance(path.points) >= radius - 1e-4, `clearance at radius ${radius}`);
    // Between the shortest routes around the bench inflated by the radius and by the class radius plus the
    // clearance margin and a cell: the path takes the shortest way the mesh allows.
    const lower = aroundBench(radius);
    const upper = aroundBench(Math.ceil(radius / nav.radius.step - 1e-4) * nav.radius.step + 2.75 * nav.cellSize);
    assert.ok(path.length >= lower - 1e-3 && path.length <= upper * 1.01, `length ${path.length} in [${lower}, ${upper}]`);
    const last = path.points.slice(-3);
    assert.ok(Math.hypot(last[0]! - 0, last[2]! - 2) < 1e-3, "ends at the target");
  }
  nav.dispose();
});

test("radius classes: a narrow gap admits a small agent and not a large one", async () => {
  const e = await engine();
  const nav = e.createNavMesh();
  const floor = floorRect(-3, -3, 3, 3, 0);
  nav.setFloor("floor", floor.vertices, floor.indices);
  // A wall across z = 0 with a 0.8 m gap at x in [-0.4, 0.4].
  nav.setObstacle("left", [{ kind: "box", center: [-1.7, 0.5, 0], half: [1.3, 0.5, 0.1] }]);
  nav.setObstacle("right", [{ kind: "box", center: [1.7, 0.5, 0], half: [1.3, 0.5, 0.1] }]);
  const small = nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 });
  assert.equal(small.status, "success");
  const large = nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.45 });
  assert.equal(large.status, "partial", "0.9 m needed, 0.8 m available");
  assert.ok(large.points[large.points.length - 1]! < 0, "the partial path ends on the start side");
  assert.equal(nav.reachable([0, 0, -2], [0, 0, 2], { radius: 0.2 }), true);
  assert.equal(nav.reachable([0, 0, -2], [0, 0, 2], { radius: 0.45 }), false);
  nav.dispose();
});

test("ignoring an obstacle admits the cells only it keeps out (walking up to a seat)", async () => {
  const nav = room(await engine());
  // 0.1 m in front of the bench's front face: inside its inflated margin for radius 0.25.
  const target: Vec3 = [0, 0, -(BENCH.half[2] + 0.1)];
  const blocked = nav.findPath([0, 0, -2], target, { radius: 0.25 });
  assert.notEqual(blocked.status, "success");
  const ignored = nav.findPath([0, 0, -2], target, { radius: 0.25, ignore: "bench" });
  assert.equal(ignored.status, "success");
  const end = ignored.points.slice(-3);
  assert.ok(Math.hypot(end[0]! - target[0], end[2]! - target[2]) < 1e-3);
  // Ignoring does not open the walls: a target 0.1 m from a wall stays out of reach.
  assert.notEqual(nav.findPath([0, 0, -2], [0, 0, -2.9], { radius: 0.25, ignore: "bench" }).status, "success");
  // The owned polygons carry the obstacle id.
  assert.ok(nav.polygons(0.25).some((polygon) => polygon.owner === "bench"));
  // An unknown id ignores nothing.
  assert.notEqual(nav.findPath([0, 0, -2], target, { radius: 0.25, ignore: "nothing" }).status, "success");
  nav.dispose();
});

test("obstacles added, replaced and removed change the mesh", async () => {
  const nav = room(await engine(), {}, false);
  // Straight walks (along x = 0, a tile border: a collinear corner may sit on it).
  const straight = (): boolean => Math.abs(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).length - 4) < 1e-3;
  assert.ok(straight(), "no obstacle: a straight line");
  nav.setObstacle("bench", [{ kind: "box", center: BENCH.center, half: BENCH.half }]);
  assert.ok(!straight());
  // Replaced by a small cylinder off the line.
  nav.setObstacle("bench", [{ kind: "cylinder", center: [2, 0.3, 0], radius: 0.2, halfHeight: 0.3 }]);
  assert.ok(straight());
  assert.equal(nav.removeObstacle("bench"), true);
  assert.equal(nav.removeObstacle("bench"), false);
  assert.deepEqual(nav.obstacleIds, []);
  // An obstacle above head height does not block; one at head height does.
  nav.setObstacle("shelf", [{ kind: "box", center: [0, 3, 0], half: [3, 0.1, 0.5] }]);
  assert.ok(straight());
  nav.setObstacle("shelf", [{ kind: "box", center: [0, 1.5, 0], half: [3, 0.1, 0.5] }]);
  assert.notEqual(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).status, "success");
  nav.dispose();
});

test("rotated boxes and hulls block their true footprint", async () => {
  const nav = room(await engine(), {}, false);
  const yaw = Math.PI / 4;
  nav.setObstacle("rotated", [{ kind: "box", center: [0, 0.5, 0], half: [1, 0.5, 0.1], rotation: [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)] }]);
  // A box's footprint: the point on its long axis is blocked, a point off the rotated axis is not.
  assert.equal(nav.wallDistance([0.5, 0, -0.5]).distance, 0, "on the rotated long axis (three.js yaw: +x to -z)");
  assert.ok(nav.wallDistance([0.5, 0, 0.5]).distance > 0.4);
  nav.setObstacle("hull", [{ kind: "hull", points: [2, 0, 2, 2.4, 0, 2, 2.2, 0, 2.4, 2.2, 1, 2.2] }]);
  assert.equal(nav.wallDistance([2.2, 0, 2.1]).nearest, "hull");
  assert.equal(nav.wallDistance([2.2, 0, 2.1]).distance, 0);
  nav.dispose();
});

test("nearest point: snapping, distance, over the mesh, and the snap limit", async () => {
  const nav = room(await engine());
  const on = nav.nearest([1, 0.01, -2], { radius: 0.2 });
  assert.ok(on && on.over && on.distance < 1e-4);
  // Inside the bench margin: snapped to its inflated edge.
  const near = nav.nearest([0, 0, -0.4], { radius: 0.2 });
  assert.ok(near && !near.over);
  assert.ok(clearance(near.point[0], near.point[2]) >= 0.2 - 1e-4);
  assert.ok(near.distance > 0.05 && near.distance < 0.25, `distance ${near.distance}`);
  // Beyond the snap extents: null.
  assert.equal(nav.nearest([10, 0, 10], { radius: 0.2 }), null);
  assert.equal(nav.nearest([0, 5, -2], { radius: 0.2 }), null, "too far above");
  // Batch form.
  const out = new Float32Array(8);
  assert.equal(nav.nearestMany([1, 0, -2, 10, 0, 10], out, { radius: 0.2 }), 1);
  assert.equal(out[3], 2);
  assert.equal(out[7], 0);
  nav.dispose();
});

test("raycast along a polyline: clear, blocked with the hit, and an off-mesh start", async () => {
  const nav = room(await engine());
  const clear = nav.raycast([-2, 0, -2, 2, 0, -2, 2, 0, 2], { radius: 0.2 });
  assert.equal(clear.clear, true);
  const hit = nav.raycast([-2, 0, -2, 0, 0, -2, 0, 0, 2], { radius: 0.2 });
  assert.equal(hit.clear, false);
  assert.equal(hit.segment, 1);
  assert.ok(hit.point && Math.abs(hit.point[2] - -(BENCH.half[2] + 0.2)) < 0.12, `hit at ${hit.point?.[2]}`);
  assert.ok(hit.normal && hit.normal[1] < -0.9, "faces the cast (-z)");
  const off = nav.raycast([0, 0, -0.35, 0, 0, -2], { radius: 0.2 });
  assert.equal(off.startOff, true);
  nav.dispose();
});

test("raycast from a start up to 1 mm off the mesh edge (counted as on it): a hit at t = 0 outward, clear inward", async () => {
  const e = await engine();
  const nav = room(e, {}, false);
  const edge = nav.nearest([2.95, 0, 0.13], { radius: 0.2 })!.point;
  const start = [edge[0] + 0.0005, 0, edge[2]];
  const out = nav.raycast([...start, edge[0] + 1, 0, edge[2] + 0.3], { radius: 0.2 });
  assert.deepEqual([out.clear, out.startOff, out.segment, out.t], [false, false, 0, 0]);
  assert.ok(out.normal && out.normal[0] < -0.99, `normal ${out.normal?.join(",")}`);
  assert.equal(nav.raycast([...start, edge[0] - 1, 0, edge[2] + 0.3], { radius: 0.2 }).clear, true);
  assert.equal(nav.raycast([...start, ...start, edge[0] - 1, 0, edge[2]], { radius: 0.2 }).clear, true, "zero-length segment");
  // Just outside a boundary vertex shared by the polygons either side of a tile border, nearest the one the cast
  // does not cross: it starts from the other.
  const tiled = room(e, { tileCells: 32, world: { min: [-4, -4], max: [4, 4] } }, false);
  const corner = tiled.nearest([0.8, 0, -2.95], { radius: 0.2 })!.point;
  for (const side of [-1, 1]) {
    const cast = tiled.raycast([0.8 + side * 0.0003, 0, corner[2] - 0.0005, 0.8 - side, 0, corner[2] + 1], { radius: 0.2 });
    assert.equal(cast.clear, true, `side ${side}`);
  }
  nav.dispose();
  tiled.dispose();
  // Under a floor 1 m up (within the vertical snap) that extends past the lower floor's edge: the cast from just
  // outside that edge is not taken over by the upper floor's polygon.
  const decked = e.createNavMesh({ agentHeight: 0.5 });
  const lower = floorRect(-3, -3, 2, 3, 0);
  const deck = floorRect(-3, -3, 3, 3, 1);
  decked.setFloor("lower", lower.vertices, lower.indices);
  decked.setFloor("deck", deck.vertices, deck.indices);
  const ledge = decked.nearest([1.95, 0, 0.13], { radius: 0.2 })!.point;
  assert.ok(Math.abs(ledge[1]) < 0.05, `lower floor ${ledge.join(",")}`);
  const below = decked.raycast([ledge[0] + 0.0005, 0, ledge[2], ledge[0] + 0.5, 0, ledge[2] + 0.1], {
    radius: 0.2,
    snap: { vertical: 1.5 }
  });
  assert.deepEqual([below.clear, below.segment, below.t], [false, 0, 0]);
  decked.dispose();
});

test("random points: within the radius, reachable, deterministic per seed", async () => {
  const nav = room(await engine());
  const a = nav.randomPoints([0, 0, -2], 1.5, 40, { radius: 0.2, seed: 42 });
  const b = nav.randomPoints([0, 0, -2], 1.5, 40, { radius: 0.2, seed: 42 });
  const c = nav.randomPoints([0, 0, -2], 1.5, 40, { radius: 0.2, seed: 43 });
  assert.equal(a.length, 120);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
  for (let i = 0; i < a.length; i += 3) {
    const p: Vec3 = [a[i]!, a[i + 1]!, a[i + 2]!];
    assert.ok(Math.hypot(p[0], p[2] + 2) <= 1.5 + 1e-4);
    assert.ok(clearance(p[0], p[2]) >= 0.2 - 1e-4);
    assert.equal(nav.reachable([0, 0, -2], p, { radius: 0.2 }), true);
  }
  nav.dispose();
});

test("wall distance: floor edges conservative within two cells, obstacles exact, ignore", async () => {
  const nav = room(await engine());
  const cell = nav.cellSize;
  const edge = nav.wallDistance([2.6, 0, -2]);
  assert.equal(edge.nearest, "edge");
  assert.ok(edge.distance >= 0.4 - 2 * cell && edge.distance <= 0.4 + 0.75 * cell, `edge ${edge.distance}`);
  const bench = nav.wallDistance([0, 0, -0.8]);
  assert.equal(bench.nearest, "bench");
  assert.ok(Math.abs(bench.distance - 0.5) < 1e-5);
  // Ignoring the bench, the nearest floor edge is 2.2 m away: beyond the reach, reported as the reach.
  assert.deepEqual(nav.wallDistance([0, 0, -0.8], "bench"), { distance: Math.fround(nav.wallReach), nearest: "edge" });
  assert.deepEqual(nav.wallDistance([9, 0, 9]), { distance: 0, nearest: null });
  nav.dispose();
});

test("box footprint: clear, blocked by an obstacle (named), off the floor, margins, ignore", async () => {
  const nav = room(await engine());
  const seat = { center: [0, 0.25, -1.5] as Vec3, yaw: 0, half: [0.5, 0.25, 0.3] as Vec3 };
  assert.deepEqual(nav.boxClear(seat), { clear: true, reason: "clear", obstacle: null });
  assert.deepEqual(nav.boxClear({ ...seat, center: [0, 0.25, -0.5] }), { clear: false, reason: "obstacle", obstacle: "bench" });
  assert.equal(nav.boxClear({ ...seat, center: [0, 0.25, -0.5] }, "bench").clear, true);
  // Margin: 0.4 m from the bench face; 0.3 m passes, 0.5 m fails; past the reach it is rejected.
  const near = { ...seat, center: [0, 0.25, -1] as Vec3 };
  assert.equal(nav.boxClear({ ...near, margin: 0.3 }).clear, true);
  assert.equal(nav.boxClear({ ...near, margin: 0.5 }).reason, "obstacle");
  rejects(() => nav.boxClear({ ...near, margin: nav.wallReach + 0.1 }), -5);
  // Rotated so a corner pokes past the floor edge.
  assert.equal(nav.boxClear({ ...seat, center: [2.6, 0.25, -2], yaw: Math.PI / 4 }).reason, "off-floor");
  assert.equal(nav.boxClear({ ...seat, center: [2.2, 0.25, -2], yaw: 0 }).clear, true);
  assert.equal(nav.boxClear({ ...seat, center: [2.2, 0.25, -2], yaw: 0, margin: 0.5 }).reason, "off-floor");
  nav.dispose();
});

test("disc floor: paths stay inside the rim by the radius", async () => {
  const e = await engine();
  const nav = e.createNavMesh();
  const disc = floorDisc([0, -0.035, 0], 4.3, 96);
  nav.setFloor("disc", disc.vertices, disc.indices);
  nav.setObstacle("stool", [{ kind: "cylinder", center: [0, 0.25, 0], radius: 0.25, halfHeight: 0.25 }]);
  const radius = 0.3;
  for (const [a, b] of [[[-3.5, 0, 0], [3.5, 0, 0]], [[-2.5, 0, -2.5], [2.5, 0, 2.5]]] as [Vec3, Vec3][]) {
    const path = nav.findPath(a, b, { radius });
    assert.equal(path.status, "success");
    for (let i = 0; i < path.points.length; i += 3) {
      const r = Math.hypot(path.points[i]!, path.points[i + 2]!);
      assert.ok(r <= 4.3 - radius + 1e-4 && r >= 0.25 + radius - 1e-4, `corner at ${r}`);
    }
  }
  // Outside the disc: partial, ending inside.
  const out = nav.findPath([0, 0, 0.9], [6, 0, 0], { radius });
  assert.equal(out.status, "partial");
  nav.dispose();
});

test("degenerate input: empty floor, invalid values, limits, all rejected with typed errors and no crash", async () => {
  const e = await engine();
  // No floor: an empty mesh.
  const empty = e.createNavMesh();
  assert.equal(empty.findPath([0, 0, 0], [1, 0, 1], { radius: 0.2 }).status, "failed");
  assert.equal(empty.nearest([0, 0, 0], { radius: 0.2 }), null);
  assert.equal(empty.randomPoints([0, 0, 0], 1, 5, { radius: 0.2, seed: 1 }).length, 0);
  assert.equal(empty.raycast([0, 0, 0, 1, 0, 0], { radius: 0.2 }).startOff, true);
  assert.equal(empty.boxClear({ center: [0, 0.1, 0], yaw: 0, half: [0.1, 0.1, 0.1] }).reason, "off-floor");
  assert.deepEqual(empty.wallDistance([0, 0, 0]), { distance: 0, nearest: null });
  assert.deepEqual(empty.polygons(0.2), []);
  // Degenerate triangles only: still empty; removing the piece empties it again.
  empty.setFloor("line", [0, 0, 0, 1, 0, 0, 2, 0, 0], [0, 1, 2]);
  assert.equal(empty.findPath([0, 0, 0], [1, 0, 0], { radius: 0.2 }).status, "failed");
  const square = floorRect(-1, -1, 1, 1, 0);
  empty.setFloor("square", square.vertices, square.indices);
  assert.equal(empty.findPath([-0.5, 0, -0.5], [0.5, 0, 0.5], { radius: 0.2 }).status, "success");
  assert.equal(empty.removeFloor("square"), true);
  assert.equal(empty.removeFloor("square"), false);
  assert.equal(empty.findPath([-0.5, 0, -0.5], [0.5, 0, 0.5], { radius: 0.2 }).status, "failed");
  empty.dispose();

  const nav = room(e);
  rejects(() => nav.setFloor("f", [0, 0, NaN, 1, 0, 0, 0, 0, 1], [0, 1, 2]), -2);
  rejects(() => nav.setFloor("f", [0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 3]), -5);
  rejects(() => nav.setFloor("f", [0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 1.5]), -5);
  rejects(() => nav.setFloor("f", [0, 0, 0, 1, 0, 0, 0, 0], [0, 1, 2]), -5);
  rejects(() => nav.setFloor("f", [0, 0, 0, 1e6, 0, 0, 0, 0, 1], [0, 1, 2]), -5);
  rejects(() => nav.setFloor("f", [0, 0, 0, 40, 0, 0, 0, 0, 1], [0, 1, 2]), -5); // outside the world
  rejects(() => nav.setFloor("f", [], []), -5);
  rejects(() => nav.setFloor("", [0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 2]), -5);
  assert.deepEqual(nav.floorPieceIds, ["floor"]);
  rejects(() => nav.setObstacle("x", [{ kind: "box", center: [0, 0, 0], half: [-1, 1, 1] }]), -5);
  rejects(() => nav.setObstacle("x", [{ kind: "box", center: [0, 0, 0], half: [0, 1, 1] }]), -5);
  rejects(() => nav.setObstacle("x", [{ kind: "box", center: [0, 0, 0], half: [1, 1, 1], rotation: [0, 0, 0, 2] }]), -3);
  rejects(() => nav.setObstacle("x", [{ kind: "box", center: [0, Infinity, 0], half: [1, 1, 1] }]), -2);
  rejects(() => nav.setObstacle("x", [{ kind: "cylinder", center: [0, 0, 0], radius: 0, halfHeight: 1 }]), -5);
  rejects(() => nav.setObstacle("x", [{ kind: "hull", points: [0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 1, 0] }]), -5);
  rejects(() => nav.setObstacle("x", [{ kind: "hull", points: new Array(3 * 65).fill(0) }]), -1);
  rejects(() => nav.setObstacle("x", []), -5);
  rejects(() => nav.setObstacle("x", new Array(33).fill({ kind: "cylinder", center: [0, 0, 0], radius: 1, halfHeight: 1 })), -1);
  rejects(() => nav.setObstacle("", [{ kind: "cylinder", center: [0, 0, 0], radius: 1, halfHeight: 1 }]), -5);
  assert.deepEqual(nav.obstacleIds, ["bench"], "nothing changed by the rejections");
  rejects(() => nav.findPath([0, 0, -2], [0, 0, 2], { radius: 1.5 }), -5);
  rejects(() => nav.findPath([0, 0, -2], [0, 0, 2], { radius: -0.1 }), -5);
  rejects(() => nav.findPath([0, NaN, -2], [0, 0, 2], { radius: 0.2 }), -2);
  rejects(() => nav.findPath([0, 0, -2], [0, 0, 2], { radius: NaN }), -2);
  rejects(() => nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2, snap: { horizontal: 0 } }), -5);
  rejects(() => nav.raycast([0, 0, 0], { radius: 0.2 }), -5);
  rejects(() => nav.randomPoints([0, 0, 0], 1, NAVIGATION_LIMITS.batch + 1, { radius: 0.2, seed: 1 }), -1);
  rejects(() => nav.randomPoints([0, 0, 0], -1, 1, { radius: 0.2, seed: 1 }), -5);
  rejects(() => nav.randomPoints([0, 0, 0], 1, 1, { radius: 0.2, seed: 1.5 }), -5);
  rejects(() => nav.boxClear({ center: [0, 0, 0], yaw: 0, half: [0, 1, 1] }), -5);
  rejects(() => nav.boxClear({ center: [0, 0, 0], yaw: NaN, half: [1, 1, 1] }), -2);
  rejects(() => nav.nearestMany([0, 0, 0], new Float32Array(2), { radius: 0.2 }), -5);
  // The mesh still works after every rejection.
  assert.equal(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).status, "success");
  nav.dispose();

  // Obstacle table: 63 ids, the 64th rejected.
  const many = room(e, {}, false);
  for (let i = 0; i < NAVIGATION_LIMITS.obstacles; i++) many.setObstacle(`o${i}`, [{ kind: "cylinder", center: [-2.5 + (i % 8) * 0.7, 0.2, -2.5 + Math.floor(i / 8) * 0.7], radius: 0.05, halfHeight: 0.2 }]);
  rejects(() => many.setObstacle("one more", [{ kind: "cylinder", center: [0, 0, 0], radius: 0.1, halfHeight: 0.1 }]), -1);
  assert.ok(many.removeObstacle("o5"));
  many.setObstacle("one more", [{ kind: "cylinder", center: [0, 0, 0], radius: 0.1, halfHeight: 0.1 }]);
  assert.ok(many.polygons(0.05).length > 0);
  many.dispose();

  // A world past the tile limit, and degenerate worlds, are rejected.
  rejects(() => e.createNavMesh({ world: { min: [-500, -500], max: [500, 500] } }), -1);
  rejects(() => e.createNavMesh({ world: { min: [1, 0], max: [0, 1] } }), -5);
  rejects(() => e.createNavMesh({ world: { min: [0, 0], max: [Infinity, 1] } }), -2);
  rejects(() => e.createNavMesh({ tileCells: 8 }), -5);
  rejects(() => e.createNavMesh({ tileCells: 64.5 }), -5);

  // Invalid configurations.
  rejects(() => e.createNavMesh({ cellSize: 0 }), -5);
  rejects(() => e.createNavMesh({ detailSampleDistance: 0 }), -5);
  rejects(() => e.createNavMesh({ radius: { max: 5, step: 0.025 } }), -5);
  rejects(() => e.createNavMesh({ radius: { max: 0.5, step: 0 } }), -5);
  rejects(() => e.createNavMesh({ agentClimb: 3 }), -5);
  rejects(() => e.createNavMesh({ cellHeight: NaN }), -2);
});

test("navmesh table: 32 live navmeshes, then a limit error; disposed meshes free their slots", async () => {
  const e = await loadNavigationEngine({ wasm });
  const live: NavMesh[] = [];
  for (let i = 0; i < NAVIGATION_LIMITS.navMeshes; i++) live.push(e.createNavMesh());
  rejects(() => e.createNavMesh(), -1);
  live.pop()!.dispose();
  live.push(e.createNavMesh());
  for (const nav of live) nav.dispose();
  assert.equal(e.navMeshCount, 0);
  const disposed = e.createNavMesh();
  disposed.dispose();
  assert.throws(() => disposed.findPath([0, 0, 0], [1, 0, 1], { radius: 0.2 }), /disposed/);
  const kept = e.createNavMesh();
  e.dispose();
  assert.equal(kept.disposed, true, "the engine disposes its navmeshes");
  assert.throws(() => e.createNavMesh(), /engine disposed/);
});

test("radius classes are kept, and a change rebuilds only the tiles it touches", async () => {
  const nav = room(await engine(), { tileCells: 16, world: { min: [-4, -4], max: [4, 4] } });
  const first = nav.prepare(0.2);
  assert.ok(first.polygons > 0 && first.tilesBuilt === first.tilesWithFloor && first.tilesBuilt > 20, `built ${first.tilesBuilt}`);
  assert.ok(Math.abs(first.classRadius - 0.2) < 1e-6);
  assert.equal(nav.prepare(0.2).tilesBuilt, 0, "up to date");
  assert.ok(Math.abs(nav.prepare(0.21).classRadius - 0.225) < 1e-6, "rounded up to the 2.5 cm class");
  for (const radius of [0.3, 0.4, 0.5, 0.2]) nav.prepare(radius);
  // A small obstacle in a corner: only the tiles within its reach rebuild.
  nav.setObstacle("post", [{ kind: "cylinder", center: [-2.5, 0.5, -2.5], radius: 0.1, halfHeight: 0.5 }]);
  const update = nav.prepare(0.2);
  assert.ok(update.tilesBuilt > 0 && update.tilesBuilt <= 9, `rebuilt ${update.tilesBuilt} of ${update.tilesWithFloor}`);
  assert.notEqual(nav.findPath([-2.5, 0, -2], [-2.5, 0, -2.9], { radius: 0.2 }).status, "success");
  nav.dispose();
});

test("determinism: repeated builds and separate module instances give identical results", async () => {
  const results: string[] = [];
  const fresh = await loadNavigationEngine({ wasm });
  for (const e of [await engine(), fresh, await engine()]) {
    const nav = room(e);
    nav.setObstacle("post", [{ kind: "cylinder", center: [1, 0.5, -1.5], radius: 0.2, halfHeight: 0.5 }]);
    const parts: number[] = [];
    for (const radius of [0.15, 0.3]) {
      for (const polygon of nav.polygons(radius)) parts.push(...polygon.vertices);
      parts.push(...nav.findPath([-2, 0, -2], [2, 0, 2], { radius }).points);
      parts.push(...nav.randomPoints([0, 0, -2], 2, 20, { radius, seed: 9 }));
    }
    results.push(Buffer.from(new Float32Array(parts).buffer).toString("base64"));
    nav.dispose();
  }
  assert.equal(results[0], results[1], "another module instance");
  assert.equal(results[0], results[2], "rebuilt");
  fresh.dispose();
});

test("memory stays flat across 1000 build and dispose cycles", async () => {
  const e = await loadNavigationEngine({ wasm });
  const cycle = () => {
    const nav = room(e);
    nav.prepare(0.2);
    nav.setObstacle("post", [{ kind: "cylinder", center: [1, 0.5, -1.5], radius: 0.2, halfHeight: 0.5 }]);
    nav.findPath([-2, 0, -2], [2, 0, 2], { radius: 0.3 });
    nav.dispose();
  };
  for (let i = 0; i < 20; i++) cycle();
  const before = e.memoryBytes;
  for (let i = 0; i < 1000; i++) cycle();
  assert.equal(e.memoryBytes, before);
  assert.equal(e.navMeshCount, 0);
  e.dispose();
});

test("a module that fails to instantiate rejects the load", async () => {
  await assert.rejects(loadNavigationEngine({ wasm: new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1]) }));
  await assert.rejects(loadNavigationEngine({ wasm: () => Promise.reject(new Error("fetch failed")) }), /fetch failed/);
});

test("a valid module with incompatible exports rejects promptly and a fresh load succeeds", { timeout: 5000 }, async () => {
  const empty = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]);
  assert.ok(WebAssembly.validate(empty));
  await assert.rejects(loadNavigationEngine({ wasm: empty }), Error);
  const fresh = await loadNavigationEngine({ wasm });
  fresh.createNavMesh().dispose();
  fresh.dispose();
});

test("tile seams: paths, raycasts, nearest points, wall distances and footprints agree with a single-tile mesh", async () => {
  const e = await engine();
  // 1.6 m tiles (25 over the world) against one 8 m tile; tile borders at x, z = -2.4, -0.8, 0.8, 2.4, and the
  // obstacles straddle them.
  const config = (tileCells: number): NavMeshConfig => ({ tileCells, world: { min: [-4, -4], max: [4, 4] } });
  const tiled = room(e, config(32));
  const single = room(e, config(160));
  for (const nav of [tiled, single]) {
    nav.setObstacle("post", [{ kind: "cylinder", center: [0.8, 0.5, -0.8], radius: 0.25, halfHeight: 0.5 }]);
    nav.setObstacle("crate", [{ kind: "box", center: [-0.8, 0.3, 0.8], half: [0.3, 0.3, 0.3], rotation: [0, Math.sin(0.3), 0, Math.cos(0.3)] }]);
  }
  assert.equal(tiled.prepare(0.2).tilesWithFloor, 25);
  assert.equal(single.prepare(0.2).tilesWithFloor, 1);
  let seed = 7;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 5.4 - 2.7;
  let compared = 0, ratio = 0, worst = 0;
  for (let i = 0; i < 60; i++) {
    const a: Vec3 = [rnd(), 0, rnd()], b: Vec3 = [rnd(), 0, rnd()];
    // Endpoints on the mesh (a point inside an obstacle snaps to a polygon a quantisation step either side of
    // the snap box's edge).
    if (!tiled.nearest(a, { radius: 0.2 })?.over || !single.nearest(b, { radius: 0.2 })?.over) continue;
    const pt = tiled.findPath(a, b, { radius: 0.2 }), ps = single.findPath(a, b, { radius: 0.2 });
    assert.equal(pt.status, ps.status, `status ${i}`);
    if (pt.status !== "success") continue;
    compared++;
    ratio += pt.length / ps.length;
    worst = Math.max(worst, pt.length / ps.length);
    // Clearance across seams (walls, bench, post and crate) at every corner and along every segment.
    for (let k = 3; k < pt.points.length; k += 3) {
      for (let u = 0; u <= 10; u++) {
        const x = pt.points[k - 3]! + ((pt.points[k]! - pt.points[k - 3]!) * u) / 10, z = pt.points[k - 1]! + ((pt.points[k + 2]! - pt.points[k - 1]!) * u) / 10;
        const d = tiled.wallDistance([x, 0, z]);
        assert.ok(d.distance >= 0.2 - 1e-4, `path ${i} at (${x}, ${z}): ${d.distance} from ${d.nearest}`);
      }
    }
  }
  assert.ok(compared > 25, `compared ${compared}`);
  // Seams cut polygons, and Detour's A* (portal midpoints) may pick another corridor: equal on average.
  assert.ok(ratio / compared < 1.02 && worst < 1.12, `length ratio mean ${ratio / compared}, worst ${worst}`);
  // A straight walk across tile borders.
  assert.equal(tiled.raycast([-2.3, 0, -2.5, 2.3, 0, -2.5], { radius: 0.2 }).clear, true);
  const blocked = tiled.raycast([-2.3, 0, -0.8, 2.3, 0, -0.8], { radius: 0.2 });
  const blockedSingle = single.raycast([-2.3, 0, -0.8, 2.3, 0, -0.8], { radius: 0.2 });
  assert.equal(blocked.clear, false);
  assert.ok(Math.abs(blocked.t - blockedSingle.t) * 4.6 < 0.1, `hit ${blocked.t} vs ${blockedSingle.t}`);
  // Nearest points and wall distances on tile borders.
  for (const p of [[0, 0, 0.8], [0.8, 0, -0.4], [-0.8, 0, 2.4], [2.4, 0, 2.4]] as Vec3[]) {
    const nt = tiled.nearest(p, { radius: 0.2 }), ns = single.nearest(p, { radius: 0.2 });
    assert.ok(nt && ns && Math.hypot(nt.point[0] - ns.point[0], nt.point[2] - ns.point[2]) < 0.1, `nearest at ${p.join(",")}`);
    const wt = tiled.wallDistance(p), ws = single.wallDistance(p);
    assert.equal(wt.nearest, ws.nearest);
    assert.ok(Math.abs(wt.distance - ws.distance) <= tiled.cellSize, `wall at ${p.join(",")}: ${wt.distance} vs ${ws.distance}`);
  }
  // Footprints straddling four tiles: clear, and against the post.
  assert.equal(tiled.boxClear({ center: [2.4, 0.25, 0.8], yaw: 0.3, half: [0.4, 0.25, 0.4] }).clear, true);
  assert.equal(tiled.boxClear({ center: [0.8, 0.25, -1.3], yaw: 0, half: [0.5, 0.25, 0.3] }).obstacle, "post");
  // Ignoring an obstacle across a seam: a stand spot 0.1 m from the post, which straddles four tiles.
  const spot: Vec3 = [0.8, 0, -0.8 - 0.25 - 0.1];
  assert.notEqual(tiled.findPath([-2, 0, -2.2], spot, { radius: 0.25 }).status, "success");
  assert.equal(tiled.findPath([-2, 0, -2.2], spot, { radius: 0.25, ignore: "post" }).status, "success");
  // Random points across the tiles are reachable.
  const random = tiled.randomPoints([0, 0, 0], 2.5, 20, { radius: 0.2, seed: 3 });
  for (let k = 0; k < random.length; k += 3) assert.equal(tiled.reachable([2.5, 0, 2.5], [random[k]!, random[k + 1]!, random[k + 2]!], { radius: 0.2 }), true);
  tiled.dispose();
  single.dispose();
});

test("floor pieces stream in and out by region", async () => {
  const e = await engine();
  const nav = e.createNavMesh({ tileCells: 32, world: { min: [-8, -4], max: [8, 4] } });
  const a = floorRect(-6, -1, -2, 1, 0), bridge = floorRect(-2, -0.5, 2, 0.5, 0), b = floorRect(2, -1, 6, 1, 0);
  nav.setFloor("a", a.vertices, a.indices);
  nav.setFloor("b", b.vertices, b.indices);
  assert.equal(nav.findPath([-5, 0, 0], [5, 0, 0], { radius: 0.2 }).status, "partial", "two islands");
  nav.setFloor("bridge", bridge.vertices, bridge.indices);
  const joined = nav.findPath([-5, 0, 0], [5, 0, 0], { radius: 0.2 });
  assert.equal(joined.status, "success");
  assert.ok(Math.abs(joined.length - 10) < 0.01);
  const removed = nav.prepare(0.2);
  assert.equal(removed.tilesBuilt, 0);
  nav.removeFloor("bridge");
  assert.ok(nav.prepare(0.2).tilesBuilt > 0);
  assert.equal(nav.findPath([-5, 0, 0], [5, 0, 0], { radius: 0.2 }).status, "partial");
  nav.removeFloor("b");
  assert.equal(nav.findPath([-5, 0, 0], [5, 0, 0], { radius: 0.2 }).status, "partial");
  assert.equal(nav.nearest([5, 0, 0], { radius: 0.2 }), null, "no floor there any more");
  nav.dispose();
});

test("a tile too tall for its heightfield is a limit error in wall distance and box queries, not missing floor", async () => {
  const e = await engine();
  const config: NavMeshConfig = { cellHeight: 0.005, agentHeight: 1.2, world: { min: [-4, -4], max: [4, 4] } };
  const low = floorRect(-1, -1, 1, 1, 0);
  const high = floorRect(-1, -1, 1, 1, 50);
  const box = { center: [0, 0.1, 0] as Vec3, yaw: 0, half: [0.1, 0.1, 0.1] as Vec3 };
  // 50 m between two floors of one tile at 5 mm cells: beyond the 8000-cell heightfield limit.
  const tall = e.createNavMesh(config);
  tall.setFloor("low", low.vertices, low.indices);
  tall.setFloor("high", high.vertices, high.indices);
  rejects(() => tall.wallDistance([0, 0, 0]), -1);
  rejects(() => tall.boxClear(box), -1);
  rejects(() => tall.prepare(0.2), -1);
  tall.dispose();
  // Control: one floor, same configuration.
  const one = e.createNavMesh(config);
  one.setFloor("low", low.vertices, low.indices);
  const wall = one.wallDistance([0, 0, 0]);
  assert.equal(wall.nearest, "edge");
  assert.ok(Math.abs(wall.distance - one.wallReach) < 1e-6, `wall ${wall.distance} vs reach ${one.wallReach}`);
  assert.deepEqual(one.boxClear(box), { clear: true, reason: "clear", obstacle: null });
  assert.equal(one.findPath([-0.5, 0, 0], [0.5, 0, 0], { radius: 0.2 }).status, "success");
  one.dispose();
});

test("agent headroom beyond 255 cell heights is rejected (compact spans hold 8-bit clearances)", async () => {
  const e = await engine();
  rejects(() => e.createNavMesh({ cellHeight: 0.01, agentHeight: 2.6 }), -5);
  rejects(() => e.createNavMesh({ cellHeight: 0.005, agentHeight: 1.3 }), -5);
  const nav = e.createNavMesh({ cellHeight: 0.01, agentHeight: 2.5, world: { min: [-4, -4], max: [4, 4] } });
  const floor = floorRect(-1, -1, 1, 1, 0);
  nav.setFloor("floor", floor.vertices, floor.indices);
  assert.equal(nav.wallDistance([0, 0, 0]).nearest, "edge");
  assert.equal(nav.findPath([-0.5, 0, 0], [0.5, 0, 0], { radius: 0.2 }).status, "success");
  nav.dispose();
});
