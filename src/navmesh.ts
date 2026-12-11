/**
 * A tiled navigation mesh over walkable floor pieces with obstacles, and its queries.
 *
 * The world is a fixed rectangle (`world`) cut into square tiles of `tileCells` cells (Detour's tiled
 * navmesh). Floor pieces (triangle meshes with string ids) can be added and removed; tiles are built for the
 * floor they hold, so regions can stream in and out. A change rebuilds only the tiles it can affect.
 *
 * Every query names an agent radius (up to `radius.max`). The radius is rounded up to a class (a multiple of
 * `radius.step`); each class is a tiled Detour mesh of the floor at least that far, plus a clearance margin
 * (cell x (0.75 + edgeMaxError): the cell and contour error, so paths keep the radius), from every floor edge
 * and obstacle. The tiles' heightfields are shared by the classes; a class builds on its first query or
 * `prepare(radius)` and later rebuilds only the tiles a change touched. At most four classes are kept (the
 * least recently used goes). Obstacles have string ids; a query may ignore one of them (planning up to a
 * seat's edge).
 *
 * Ownership (M0): the mesh owns its native navmesh until `dispose()` (or the engine's); the native side
 * copies the floor and obstacles, so callers keep their arrays. Results are fresh JS values.
 */
import { NavigationInputError, NAVIGATION_LIMITS, type NavigationEngine } from "./engine.js";

/** World-space point (Y up). */
export type Vec3 = readonly [number, number, number];
/** Rotation quaternion x y z w. */
export type Quat = readonly [number, number, number, number];

export interface NavMeshConfig {
  /** Horizontal cell size (m); default 0.05. Edges and clearances are resolved to about this. */
  cellSize?: number;
  /** Vertical cell size (m); default 0.02. */
  cellHeight?: number;
  /** Headroom an agent needs (m): the tallest supported agent, at most 255 cell heights; default 2.6. */
  agentHeight?: number;
  /** Step an agent climbs (m); default 0.2. */
  agentClimb?: number;
  /** Steepest walkable floor (degrees); default 45. */
  maxSlope?: number;
  /** World rectangle (x, z) the floor must lie in; default -32..32 m on both axes. At most 1024 tiles. */
  world?: { min: readonly [number, number]; max: readonly [number, number] };
  /** Tile edge in cells; default 64 (3.2 m at the default cell size). */
  tileCells?: number;
  /** Largest agent radius (m, at most 2) and the class step radii are rounded up to; default 0.6 in 0.025 steps. */
  radius?: { max: number; step: number };
  /** Clearance subtracted before quantising (m), covering cell discretisation; default half a cell. */
  clearanceMargin?: number;
  /** Contour simplification error (cells); default 1. */
  edgeMaxError?: number;
  /** Longest polygon edge (m); 0 (default) for no limit. */
  edgeMaxLength?: number;
  /** Detail-mesh height sample spacing (m), at least the cell size; default 6 cells. */
  detailSampleDistance?: number;
  /** Detail-mesh height error (m); default 0.02. */
  detailSampleMaxError?: number;
  /** Region partition; default "watershed". */
  partition?: "watershed" | "monotone" | "layers";
  /** Isolated floor islands smaller than this (cells) are dropped; default 16. */
  minRegionArea?: number;
}

/** An obstacle shape: an oriented box, a vertical cylinder, or the convex hull of points (xyz triples). */
export type ObstacleShape =
  | { kind: "box"; center: Vec3; half: Vec3; rotation?: Quat }
  | { kind: "cylinder"; center: Vec3; radius: number; halfHeight: number }
  | { kind: "hull"; points: ArrayLike<number> };

export interface QueryOptions {
  /** Agent radius (m), in [0, radius.max]; rounded up to the class step. */
  radius: number;
  /** An obstacle id the query treats as absent (unknown ids ignore nothing). */
  ignore?: string;
  /** Search extents for points off the mesh (m); default horizontal 0.5, vertical 1. */
  snap?: { horizontal?: number; vertical?: number };
}

export interface BuildStats {
  totalMs: number;
  rasterMs: number;
  classifyMs: number;
  regionMs: number;
  contourMs: number;
  polygonMs: number;
  detailMs: number;
  spans: number;
  regions: number;
  polygons: number;
  vertices: number;
  detailTriangles: number;
  dataBytes: number;
  /** The class radius built. */
  classRadius: number;
  /** Tiles rebuilt by this update, and tiles holding floor. */
  tilesBuilt: number;
  tilesWithFloor: number;
}

export interface NearestPoint {
  point: Vec3;
  /** Planar distance from the query point. */
  distance: number;
  /** The query point lies over the admitted polygon (its planar position is on the mesh). */
  over: boolean;
}

export type PathStatus = "success" | "partial" | "failed";

export interface PathResult {
  /**
   * success: the target lies over the admitted mesh and is reached; partial: the path ends at the reachable
   * point nearest the target (a target off the admitted mesh or inside an obstacle's margin, another island);
   * failed: no admitted mesh within the snap extents of the start.
   */
  status: PathStatus;
  /** String-pulled corners from the snapped start to the end, xyz each (empty when failed). */
  points: Float32Array;
  /** Polyline length (m). */
  length: number;
}

export interface RaycastResult {
  /** Every segment stays on the admitted mesh. */
  clear: boolean;
  /** The first point is not over the admitted mesh (within the snap extents). */
  startOff: boolean;
  /** First blocked segment (-1 when clear or startOff). */
  segment: number;
  /** Hit parameter along that segment, in [0, 1). */
  t: number;
  /** Where the cast stopped (the last point when clear; the nearest admitted point when startOff, if any). */
  point: Vec3 | null;
  /** Planar wall normal at the hit (x, z). */
  normal: readonly [number, number] | null;
}

export interface WallDistance {
  /** Planar distance (m) to the nearest floor edge or obstacle; 0 off the floor. */
  distance: number;
  /** The nearest obstacle's id, "edge" for a floor edge, null when the point is not over walkable floor. */
  nearest: string | null;
}

export interface BoxQuery {
  /** Box centre (its base is center.y - half.y). */
  center: Vec3;
  /** Rotation about +Y (radians; yaw 0 keeps local axes on world axes). */
  yaw: number;
  half: Vec3;
  /** Required gap to obstacles and floor edges (m), at most `wallReach`; default 0. */
  margin?: number;
}

export interface BoxClearResult {
  clear: boolean;
  /** Why not: off the walkable floor (or nearer than margin to its edge), or an obstacle (its id). */
  reason: "clear" | "off-floor" | "obstacle";
  obstacle: string | null;
}

export interface NavPolygon {
  /** null: clear for the class radius; an obstacle id: usable only when that obstacle is ignored. */
  owner: string | null;
  /** Vertices xyz. */
  vertices: Float32Array;
}

const CONFIG_FLOATS = 19;
const STATS_FLOATS = 16;
const PATH_HEADER = 12;
const DEFAULT_SNAP_H = 0.5;
const DEFAULT_SNAP_V = 1;
const PARTITIONS = { watershed: 0, monotone: 1, layers: 2 } as const;
const SHAPE_BOX = 1;
const SHAPE_CYLINDER = 2;
const SHAPE_HULL = 3;

/** Resolved defaults (exported for callers that size things from them). */
export const DEFAULT_NAVMESH_CONFIG = {
  cellSize: 0.05,
  cellHeight: 0.02,
  agentHeight: 2.6,
  agentClimb: 0.2,
  maxSlope: 45,
  radius: { max: 0.6, step: 0.025 },
  world: { min: [-32, -32], max: [32, 32] },
  tileCells: 64,
  edgeMaxError: 1,
  edgeMaxLength: 0,
  detailSampleMaxError: 0.02,
  partition: "watershed",
  minRegionArea: 16
} as const;

export class NavMesh {
  private handle: number;
  private readonly obstacles = new SlotIds(NAVIGATION_LIMITS.obstacles);
  private readonly floors = new SlotIds(NAVIGATION_LIMITS.floors);
  private lastStats: BuildStats | null = null;
  /** Resolved radius limit and class step (m). */
  readonly radius: { readonly max: number; readonly step: number };
  readonly cellSize: number;
  /** Floor edges further than this (m) report this distance (wallDistance): a tile border's reach. */
  readonly wallReach: number;

  /** @internal Use NavigationEngine.createNavMesh. */
  constructor(
    private readonly engine: NavigationEngine,
    config: NavMeshConfig,
    private readonly onDispose: () => void
  ) {
    const d = DEFAULT_NAVMESH_CONFIG;
    const radius = config.radius ?? d.radius;
    const cellSize = config.cellSize ?? d.cellSize;
    const partition = PARTITIONS[config.partition ?? d.partition];
    const world = config.world ?? d.world;
    const margin = config.clearanceMargin ?? cellSize * (0.75 + (config.edgeMaxError ?? d.edgeMaxError));
    if (partition === undefined) throw new NavigationInputError("createNavMesh", -5);
    const values = [
      cellSize,
      config.cellHeight ?? d.cellHeight,
      config.agentHeight ?? d.agentHeight,
      config.agentClimb ?? d.agentClimb,
      config.maxSlope ?? d.maxSlope,
      radius.step,
      radius.max,
      margin,
      config.edgeMaxError ?? d.edgeMaxError,
      config.edgeMaxLength ?? d.edgeMaxLength,
      config.detailSampleDistance ?? 6 * cellSize,
      config.detailSampleMaxError ?? d.detailSampleMaxError,
      partition,
      config.minRegionArea ?? d.minRegionArea,
      config.tileCells ?? d.tileCells,
      world.min[0],
      world.min[1],
      world.max[0],
      world.max[1]
    ];
    if (values.length !== CONFIG_FLOATS) throw new Error("waifu-navigation: config layout");
    this.handle = engine.withRegion(CONFIG_FLOATS, (p) => {
      engine.writeFloats(p, values);
      return engine.call("createNavMesh", "rn_create", p, CONFIG_FLOATS);
    });
    this.radius = { max: radius.max, step: radius.step };
    this.cellSize = cellSize;
    this.wallReach = radius.max + margin;
  }

  get disposed(): boolean {
    return this.handle === 0;
  }

  /** The statistics of the last build `prepare` returned (null before). */
  get stats(): BuildStats | null {
    return this.lastStats;
  }

  /**
   * Adds or replaces the floor piece `id`: vertices xyz (inside the world rectangle) and triangle indices (a b c
   * per triangle, facing up: (b - a) x (c - a) points to +Y). The tiles the old and new piece overlap rebuild.
   */
  setFloor(id: string, vertices: ArrayLike<number>, indices: ArrayLike<number>): void {
    const h = this.live();
    if (typeof id !== "string" || id.length === 0) throw new NavigationInputError("setFloor", -5);
    if (vertices.length % 3 !== 0 || indices.length % 3 !== 0 || vertices.length === 0 || indices.length === 0) throw new NavigationInputError("setFloor", -5);
    const nv = vertices.length / 3;
    const nt = indices.length / 3;
    if (nv > NAVIGATION_LIMITS.floorVertices || nt > NAVIGATION_LIMITS.floorTriangles) throw new NavigationInputError("setFloor", -1);
    // Indices travel as int32: anything but an integer would be coerced (NaN to 0), so it is rejected here.
    for (let i = 0; i < indices.length; i++) {
      const index = indices[i]!;
      if (!Number.isInteger(index) || index < 0 || index >= nv) throw new NavigationInputError("setFloor", -5);
    }
    const slot = this.floors.slotFor(id);
    if (slot < 0) throw new NavigationInputError("setFloor", -1);
    const e = this.engine;
    e.withRegion(vertices.length + indices.length, (p) => {
      e.writeFloats(p, vertices);
      const tris = p + vertices.length * 4;
      e.writeInts(tris, indices);
      e.call("setFloor", "rn_set_floor", h, slot, p, nv, tris, nt);
    });
    this.floors.assign(id, slot);
  }

  /** Removes the floor piece `id` (its tiles rebuild without it); false when there is none. */
  removeFloor(id: string): boolean {
    const h = this.live();
    const slot = this.floors.slotOf(id);
    if (slot === undefined) return false;
    this.engine.call("removeFloor", "rn_remove_floor", h, slot);
    this.floors.release(id, slot);
    return true;
  }

  get floorPieceIds(): string[] {
    return this.floors.ids();
  }

  /** Adds or replaces an obstacle (one or more shapes) under `id`. */
  setObstacle(id: string, shapes: readonly ObstacleShape[]): void {
    const h = this.live();
    if (typeof id !== "string" || id.length === 0 || shapes.length === 0) throw new NavigationInputError("setObstacle", -5);
    if (shapes.length > NAVIGATION_LIMITS.shapesPerObstacle) throw new NavigationInputError("setObstacle", -1);
    const records = encodeShapes(shapes);
    const slot = this.obstacles.slotFor(id);
    if (slot < 0) throw new NavigationInputError("setObstacle", -1);
    const e = this.engine;
    e.withRegion(records.length, (p) => {
      e.writeFloats(p, records);
      e.call("setObstacle", "rn_set_obstacle", h, slot, p, records.length);
    });
    this.obstacles.assign(id, slot);
  }

  /** Removes an obstacle; false when no obstacle has that id. */
  removeObstacle(id: string): boolean {
    const h = this.live();
    const slot = this.obstacles.slotOf(id);
    if (slot === undefined) return false;
    this.engine.call("removeObstacle", "rn_remove_obstacle", h, slot);
    this.obstacles.release(id, slot);
    return true;
  }

  hasObstacle(id: string): boolean {
    return this.obstacles.slotOf(id) !== undefined;
  }

  get obstacleIds(): string[] {
    return this.obstacles.ids();
  }

  /**
   * Brings the class for `radius` up to date (queries do this themselves; this moves the cost out of a query,
   * e.g. after a scale or obstacle change). Returns the statistics of the last update (tilesBuilt 0 when the
   * class was already up to date and nothing was rebuilt).
   */
  prepare(radius: number): BuildStats {
    const h = this.live();
    const e = this.engine;
    const stats = e.withRegion(STATS_FLOATS, (p) => {
      e.call("prepare", "rn_build", h, radius, p);
      return e.readFloats(p, STATS_FLOATS);
    });
    this.lastStats = {
      totalMs: stats[0]!,
      rasterMs: stats[1]!,
      classifyMs: stats[2]!,
      regionMs: stats[3]!,
      contourMs: stats[4]!,
      polygonMs: stats[5]!,
      detailMs: stats[6]!,
      tilesBuilt: stats[7]!,
      tilesWithFloor: stats[8]!,
      spans: stats[9]!,
      regions: stats[10]!,
      polygons: stats[11]!,
      vertices: stats[12]!,
      detailTriangles: stats[13]!,
      dataBytes: stats[14]!,
      classRadius: stats[15]!
    };
    return this.lastStats;
  }

  /** The admitted point nearest `point` within the snap extents, or null. */
  nearest(point: Vec3, options: QueryOptions): NearestPoint | null {
    const out = new Float32Array(4);
    this.nearestMany(point, out, options);
    if (out[3] === 0) return null;
    const snapped: Vec3 = [out[0]!, out[1]!, out[2]!];
    return { point: snapped, distance: Math.hypot(snapped[0] - point[0], snapped[2] - point[2]), over: out[3] === 2 };
  }

  /**
   * Batch nearest: points xyz each; out receives 4 floats per point (x y z, flag: 0 none, 1 snapped, 2 the
   * point is over the polygon). Returns how many were found.
   */
  nearestMany(points: ArrayLike<number>, out: Float32Array, options: QueryOptions): number {
    const h = this.live();
    const n = pointCount(points, "nearest");
    if (out.length < 4 * n) throw new NavigationInputError("nearest", -5);
    const q = this.queryArgs(options);
    const e = this.engine;
    return e.withRegion(7 * n, (p) => {
      e.writeFloats(p, points);
      const o = p + 3 * n * 4;
      const found = e.call("nearest", "rn_nearest", h, p, n, q.radius, q.ignore, q.snapH, q.snapV, o);
      out.set(e.readFloats(o, 4 * n));
      return found;
    });
  }

  /** A string-pulled path from `from` to `to` (see PathResult). */
  findPath(from: Vec3, to: Vec3, options: QueryOptions, maxPoints: number = NAVIGATION_LIMITS.pathPoints): PathResult {
    const h = this.live();
    const q = this.queryArgs(options);
    if (!Number.isInteger(maxPoints) || maxPoints < 2 || maxPoints > NAVIGATION_LIMITS.pathPoints) throw new NavigationInputError("findPath", -5);
    const e = this.engine;
    return e.withRegion(6 + PATH_HEADER + 3 * maxPoints, (p) => {
      e.writeFloats(p, from);
      e.writeFloats(p, to, 3);
      const o = p + 6 * 4;
      const n = e.call("findPath", "rn_find_path", h, p, q.radius, q.ignore, q.snapH, q.snapV, o, maxPoints);
      const status = e.readFloat(o, 0);
      return {
        status: status === 0 ? "success" : status === 1 ? "partial" : "failed",
        points: e.readFloats(o, 3 * n, PATH_HEADER),
        length: e.readFloat(o, 8)
      };
    });
  }

  /** Whether `to` lies over the admitted mesh and is reachable from `from` (findPath's success). */
  reachable(from: Vec3, to: Vec3, options: QueryOptions): boolean {
    return this.findPath(from, to, options).status === "success";
  }

  /** Casts the polyline (xyz each, at least two points) along the admitted mesh. */
  raycast(points: ArrayLike<number>, options: QueryOptions): RaycastResult {
    const h = this.live();
    const n = pointCount(points, "raycast");
    if (n < 2) throw new NavigationInputError("raycast", -5);
    const q = this.queryArgs(options);
    const e = this.engine;
    return e.withRegion(3 * n + 7, (p) => {
      e.writeFloats(p, points);
      const o = p + 3 * n * 4;
      e.call("raycast", "rn_raycast", h, p, n, q.radius, q.ignore, q.snapH, q.snapV, o);
      const r = e.readFloats(o, 7);
      const segment = r[0]!;
      if (segment === -2) {
        return { clear: false, startOff: true, segment: -1, t: 0, point: r[1]! >= 0 ? [r[2]!, r[3]!, r[4]!] : null, normal: null };
      }
      if (segment === -1) return { clear: true, startOff: false, segment: -1, t: 1, point: [r[2]!, r[3]!, r[4]!], normal: null };
      return { clear: false, startOff: false, segment, t: r[1]!, point: [r[2]!, r[3]!, r[4]!], normal: [r[5]!, r[6]!] };
    });
  }

  /**
   * Up to `count` random admitted points reachable from near `center` and within `maxRadius` (planar) of it,
   * xyz each. Deterministic for a seed (a 32-bit integer) and an unchanged mesh.
   */
  randomPoints(center: Vec3, maxRadius: number, count: number, options: QueryOptions & { seed: number }): Float32Array {
    const h = this.live();
    const q = this.queryArgs(options);
    if (!Number.isInteger(count) || count < 0) throw new NavigationInputError("randomPoints", -5);
    if (count > NAVIGATION_LIMITS.batch) throw new NavigationInputError("randomPoints", -1);
    if (!Number.isInteger(options.seed) || options.seed < 0 || options.seed > 0xffffffff) throw new NavigationInputError("randomPoints", -5);
    const e = this.engine;
    return e.withRegion(3 + 3 * count, (p) => {
      e.writeFloats(p, center);
      const o = p + 12;
      const n = e.call("randomPoints", "rn_random", h, p, maxRadius, count, options.seed >>> 0, q.radius, q.ignore, q.snapH, q.snapV, o);
      return e.readFloats(o, 3 * n);
    });
  }

  /** Distance from `point` to the nearest floor edge or obstacle (other than `ignore`), at most `wallReach`. */
  wallDistance(point: Vec3, ignore?: string): WallDistance {
    const out = new Float32Array(2);
    this.wallDistanceMany(point, out, ignore);
    return this.wallResult(out[0]!, out[1]!);
  }

  /** Batch wall distance: out receives [distance, owner slot] per point (decode with `wallNearest`). */
  wallDistanceMany(points: ArrayLike<number>, out: Float32Array, ignore?: string): void {
    const h = this.live();
    const n = pointCount(points, "wallDistance");
    if (out.length < 2 * n) throw new NavigationInputError("wallDistance", -5);
    const slot = this.ignoreSlot(ignore);
    const e = this.engine;
    e.withRegion(5 * n, (p) => {
      e.writeFloats(p, points);
      const o = p + 3 * n * 4;
      e.call("wallDistance", "rn_wall_distance", h, p, n, slot, o);
      out.set(e.readFloats(o, 2 * n));
    });
  }

  /** The `nearest` of a wallDistanceMany owner slot. */
  wallNearest(owner: number): string | null {
    return this.wallResult(0, owner).nearest;
  }

  /** Whether an upright box stands on walkable floor, clear of obstacles (other than `ignore`) by its margin. */
  boxClear(box: BoxQuery, ignore?: string): BoxClearResult {
    const h = this.live();
    const slot = this.ignoreSlot(ignore);
    const e = this.engine;
    return e.withRegion(9, (p) => {
      e.writeFloats(p, [box.center[0], box.center[1], box.center[2], box.yaw, box.half[0], box.half[1], box.half[2], box.margin ?? 0]);
      const o = p + 8 * 4;
      const code = e.call("boxClear", "rn_box_clear", h, p, slot, o);
      if (code === 0) return { clear: true, reason: "clear", obstacle: null };
      if (code === 1) return { clear: false, reason: "off-floor", obstacle: null };
      return { clear: false, reason: "obstacle", obstacle: this.obstacles.idAt(e.readFloat(o)) };
    });
  }

  /** The class mesh's polygons for `radius` (display, tests). */
  polygons(radius: number): NavPolygon[] {
    const h = this.live();
    const e = this.engine;
    const need = e.call("polygons", "rn_export", h, radius, 0, 0);
    const data = e.withRegion(Math.max(need, 1), (p) => {
      e.call("polygons", "rn_export", h, radius, p, need);
      return e.readFloats(p, need);
    });
    const polygons: NavPolygon[] = [];
    for (let at = 0; at < data.length; ) {
      const flags = data[at + 1]!;
      const n = data[at + 2]!;
      polygons.push({ owner: flags > 0 ? this.obstacles.idAt(flags - 1) : null, vertices: data.slice(at + 3, at + 3 + 3 * n) });
      at += 3 + 3 * n;
    }
    return polygons;
  }

  /** Frees the native navmesh. Further calls throw. */
  dispose(): void {
    if (this.handle === 0) return;
    const h = this.handle;
    this.handle = 0;
    this.onDispose();
    this.engine.call("dispose", "rn_destroy", h);
  }

  private live(): number {
    if (this.handle === 0) throw new Error("waifu-navigation: navmesh disposed");
    this.engine.assertLive();
    return this.handle;
  }

  private ignoreSlot(ignore: string | undefined): number {
    if (ignore === undefined) return -1;
    return this.obstacles.slotOf(ignore) ?? -1;
  }

  private queryArgs(options: QueryOptions): { radius: number; ignore: number; snapH: number; snapV: number } {
    return {
      radius: options.radius,
      ignore: this.ignoreSlot(options.ignore),
      snapH: options.snap?.horizontal ?? DEFAULT_SNAP_H,
      snapV: options.snap?.vertical ?? DEFAULT_SNAP_V
    };
  }

  private wallResult(distance: number, owner: number): WallDistance {
    if (owner === -2) return { distance: 0, nearest: null };
    if (owner === -1) return { distance, nearest: "edge" };
    return { distance, nearest: this.obstacles.idAt(owner) };
  }
}

/**
 * String ids over a native slot table (floor pieces, obstacles). A set takes `slotFor` its id, makes the native call
 * and then `assign`s it, so a rejected call leaves the table unchanged.
 */
class SlotIds {
  private readonly slots = new Map<string, number>();
  private readonly byIndex: (string | null)[];

  constructor(capacity: number) {
    this.byIndex = new Array<string | null>(capacity).fill(null);
  }

  slotOf(id: string): number | undefined {
    return this.slots.get(id);
  }

  /** The slot `id` holds, else a free one (-1 when the table is full). */
  slotFor(id: string): number {
    return this.slots.get(id) ?? this.byIndex.indexOf(null);
  }

  idAt(slot: number): string | null {
    return this.byIndex[slot] ?? null;
  }

  assign(id: string, slot: number): void {
    this.slots.set(id, slot);
    this.byIndex[slot] = id;
  }

  release(id: string, slot: number): void {
    this.slots.delete(id);
    this.byIndex[slot] = null;
  }

  ids(): string[] {
    return [...this.slots.keys()];
  }
}

function pointCount(points: ArrayLike<number>, operation: string): number {
  if (points.length % 3 !== 0) throw new NavigationInputError(operation, -5);
  const n = points.length / 3;
  if (n > NAVIGATION_LIMITS.batch) throw new NavigationInputError(operation, -1);
  return n;
}

function encodeShapes(shapes: readonly ObstacleShape[]): number[] {
  const out: number[] = [];
  for (const shape of shapes) {
    if (shape.kind === "box") {
      const q = shape.rotation ?? [0, 0, 0, 1];
      out.push(SHAPE_BOX, shape.center[0], shape.center[1], shape.center[2], q[0], q[1], q[2], q[3], shape.half[0], shape.half[1], shape.half[2]);
    } else if (shape.kind === "cylinder") {
      out.push(SHAPE_CYLINDER, shape.center[0], shape.center[1], shape.center[2], shape.radius, shape.halfHeight);
    } else if (shape.kind === "hull") {
      if (shape.points.length % 3 !== 0) throw new NavigationInputError("setObstacle", -5);
      const n = shape.points.length / 3;
      if (n > NAVIGATION_LIMITS.hullPoints) throw new NavigationInputError("setObstacle", -1);
      out.push(SHAPE_HULL, n);
      for (let i = 0; i < shape.points.length; i++) out.push(shape.points[i]!);
    } else {
      throw new NavigationInputError("setObstacle", -5);
    }
  }
  return out;
}

/** A flat floor disc (triangle fan) facing +Y: vertices and indices for setFloor. */
export function floorDisc(center: Vec3, radius: number, segments = 64): { vertices: Float32Array; indices: Uint32Array } {
  if (!(radius > 0) || !Number.isInteger(segments) || segments < 3) throw new NavigationInputError("floorDisc", -5);
  const vertices = new Float32Array(3 * (segments + 1));
  vertices.set(center, 0);
  for (let i = 0; i < segments; i++) {
    const a = (2 * Math.PI * i) / segments;
    vertices.set([center[0] + radius * Math.cos(a), center[1], center[2] + radius * Math.sin(a)], 3 * (i + 1));
  }
  const indices = new Uint32Array(3 * segments);
  for (let i = 0; i < segments; i++) indices.set([0, 1 + ((i + 1) % segments), 1 + i], 3 * i);
  return { vertices, indices };
}

/** A flat floor rectangle facing +Y between (minX, minZ) and (maxX, maxZ) at height y. */
export function floorRect(minX: number, minZ: number, maxX: number, maxZ: number, y: number): { vertices: Float32Array; indices: Uint32Array } {
  if (!(maxX > minX && maxZ > minZ)) throw new NavigationInputError("floorRect", -5);
  return {
    vertices: new Float32Array([minX, y, minZ, maxX, y, minZ, maxX, y, maxZ, minX, y, maxZ]),
    indices: new Uint32Array([0, 2, 1, 0, 3, 2])
  };
}
