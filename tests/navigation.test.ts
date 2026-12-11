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
  nav.setFloor(floor.vertices, floor.indices);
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
  nav.setFloor(floor.vertices, floor.indices);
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
  const straight = nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 });
  assert.equal(straight.points.length, 6, "no obstacle: a straight line");
  nav.setObstacle("bench", [{ kind: "box", center: BENCH.center, half: BENCH.half }]);
  assert.ok(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).points.length > 6);
  // Replaced by a small cylinder off the line.
  nav.setObstacle("bench", [{ kind: "cylinder", center: [2, 0.3, 0], radius: 0.2, halfHeight: 0.3 }]);
  assert.equal(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).points.length, 6);
  assert.equal(nav.removeObstacle("bench"), true);
  assert.equal(nav.removeObstacle("bench"), false);
  assert.deepEqual(nav.obstacleIds, []);
  // An obstacle above head height does not block; one at head height does.
  nav.setObstacle("shelf", [{ kind: "box", center: [0, 3, 0], half: [3, 0.1, 0.5] }]);
  assert.equal(nav.findPath([0, 0, -2], [0, 0, 2], { radius: 0.2 }).points.length, 6);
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
  const edge = nav.wallDistance([2, 0, -2]);
  assert.equal(edge.nearest, "edge");
  assert.ok(edge.distance >= 1 - 2 * cell && edge.distance <= 1 + 0.75 * cell, `edge ${edge.distance}`);
  const bench = nav.wallDistance([0, 0, -1]);
  assert.equal(bench.nearest, "bench");
  assert.ok(Math.abs(bench.distance - 0.7) < 1e-5);
  assert.equal(nav.wallDistance([0, 0, -1], "bench").nearest, "edge");
  assert.deepEqual(nav.wallDistance([9, 0, 9]), { distance: 0, nearest: null });
  nav.dispose();
});

test("box footprint: clear, blocked by an obstacle (named), off the floor, margins, ignore", async () => {
  const nav = room(await engine());
  const seat = { center: [0, 0.25, -1.5] as Vec3, yaw: 0, half: [0.5, 0.25, 0.3] as Vec3 };
  assert.deepEqual(nav.boxClear(seat), { clear: true, reason: "clear", obstacle: null });
  assert.deepEqual(nav.boxClear({ ...seat, center: [0, 0.25, -0.5] }), { clear: false, reason: "obstacle", obstacle: "bench" });
  assert.equal(nav.boxClear({ ...seat, center: [0, 0.25, -0.5] }, "bench").clear, true);
  // Margin: 0.9 m from the bench face; 1 m margin fails, 0.5 m passes.
  assert.equal(nav.boxClear({ ...seat, margin: 0.5 }).clear, true);
  assert.equal(nav.boxClear({ ...seat, margin: 1 }).reason, "obstacle");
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
  nav.setFloor(disc.vertices, disc.indices);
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
  // Empty floor: an empty mesh.
  const empty = e.createNavMesh();
  assert.equal(empty.findPath([0, 0, 0], [1, 0, 1], { radius: 0.2 }).status, "failed");
  assert.equal(empty.nearest([0, 0, 0], { radius: 0.2 }), null);
  assert.equal(empty.randomPoints([0, 0, 0], 1, 5, { radius: 0.2, seed: 1 }).length, 0);
  assert.equal(empty.raycast([0, 0, 0, 1, 0, 0], { radius: 0.2 }).startOff, true);
  assert.equal(empty.boxClear({ center: [0, 0.1, 0], yaw: 0, half: [0.1, 0.1, 0.1] }).reason, "off-floor");
  assert.deepEqual(empty.polygons(0.2), []);
  // Degenerate triangles only: still empty.
  empty.setFloor([0, 0, 0, 1, 0, 0, 2, 0, 0], [0, 1, 2]);
  assert.equal(empty.findPath([0, 0, 0], [1, 0, 0], { radius: 0.2 }).status, "failed");
  empty.dispose();

  const nav = room(e);
  rejects(() => nav.setFloor([0, 0, NaN, 1, 0, 0, 0, 0, 1], [0, 1, 2]), -2);
  rejects(() => nav.setFloor([0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 3]), -5);
  rejects(() => nav.setFloor([0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 1.5]), -5);
  rejects(() => nav.setFloor([0, 0, 0, 1, 0, 0, 0, 0], [0, 1, 2]), -5);
  rejects(() => nav.setFloor([0, 0, 0, 1e6, 0, 0, 0, 0, 1], [0, 1, 2]), -5);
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

  // A grid past the cell limit fails at build with a limit error, and the mesh stays usable.
  const huge = e.createNavMesh({ cellSize: 0.01 });
  const big = floorRect(-50, -50, 50, 50, 0);
  huge.setFloor(big.vertices, big.indices);
  rejects(() => huge.prepare(0.2), -1);
  const small = floorRect(-1, -1, 1, 1, 0);
  huge.setFloor(small.vertices, small.indices);
  assert.ok(huge.prepare(0.2).polygons > 0);
  huge.dispose();

  // Invalid configurations.
  rejects(() => e.createNavMesh({ cellSize: 0 }), -5);
  rejects(() => e.createNavMesh({ detailSampleDistance: 0 }), -5);
  rejects(() => e.createNavMesh({ radius: { max: 5, step: 0.025 } }), -5);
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

test("radius classes are kept (at most four) and rebuilt after a change", async () => {
  const nav = room(await engine());
  const first = nav.prepare(0.2);
  assert.ok(first.polygons > 0);
  assert.ok(Math.abs(first.classRadius - 0.2) < 1e-6);
  assert.ok(Math.abs(nav.prepare(0.21).classRadius - 0.225) < 1e-6, "rounded up to the 2.5 cm class");
  for (const radius of [0.3, 0.4, 0.5, 0.2]) nav.prepare(radius);
  // A change invalidates every class; the next query rebuilds.
  nav.setObstacle("post", [{ kind: "cylinder", center: [0, 0.5, -2], radius: 0.1, halfHeight: 0.5 }]);
  assert.notEqual(nav.findPath([-1, 0, -2], [1, 0, -2], { radius: 0.2 }).points.length, 6);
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
