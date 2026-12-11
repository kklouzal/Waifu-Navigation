/**
 * The native shim (native/rn_recast.cpp) as JS sees it: its error codes, its limits, and the call and heap
 * surface engine.ts and navmesh.ts use. This module imports neither of them, so they both depend on it and not
 * on each other's internals. Callers of the package work with numbers, typed arrays and string obstacle ids.
 *
 * Boundary contract: every value passed in is validated by the native shim (finite numbers, ranges, counts,
 * shape records, handles) and a rejection throws a NavigationInputError here. Nothing reaches Recast or
 * Detour unchecked: their release builds do not check input.
 *
 * Memory: the shim wrapper owns one scratch region in WASM memory (allocated once). Calls copy their inputs
 * into it and results out of it; inputs larger than the scratch (floor meshes, big batches) take a temporary
 * region freed before the call returns. The heap views are re-read on every call, because memory growth
 * replaces the buffer.
 */
import type { RecastModule } from "../wasm/recast.mjs";

export class NavigationInputError extends Error {
  constructor(
    readonly operation: string,
    readonly code: number
  ) {
    super(`waifu-navigation: ${operation} rejected (${ERROR_TEXT[code] ?? `error ${code}`})`);
    this.name = "NavigationInputError";
  }
}

const ERROR_TEXT: Record<number, string> = {
  [-1]: "limit exceeded",
  [-2]: "non-finite value",
  [-3]: "quaternion not unit length",
  [-4]: "invalid handle or obstacle",
  [-5]: "invalid parameter",
  [-6]: "invalid state",
  [-7]: "out of memory",
  [-8]: "navmesh build failed"
};

/** Limits enforced by the native shim (RN_MAX_* in native/rn_recast.cpp). */
export const NAVIGATION_LIMITS = {
  /** Live navmeshes per engine. */
  navMeshes: 32,
  /** Obstacles per navmesh (ids). */
  obstacles: 63,
  /** Floor pieces per navmesh (ids). */
  floors: 64,
  /** Tiles in a navmesh's world rectangle. */
  tiles: 1024,
  /** Shapes per obstacle. */
  shapesPerObstacle: 32,
  /** Points of a hull shape. */
  hullPoints: 64,
  floorVertices: 1 << 18,
  floorTriangles: 1 << 18,
  /** Cells of a padded tile ((tileCells + 2 border) squared). */
  cells: 1 << 22,
  /** Points per batch query. */
  batch: 65536,
  /** Points of a returned path. */
  pathPoints: 1024
} as const;

/** Floats in the scratch region (256 KiB). */
const SCRATCH_FLOATS = 65536;

/**
 * @internal The loaded module's shim calls and heap access, owned by one NavigationEngine and shared with its
 * navmeshes. `dispose()` frees the scratch region; the engine disposes its navmeshes first.
 */
export class NativeShim {
  private readonly scratch: number;
  private disposed = false;

  constructor(private readonly module: RecastModule) {
    this.scratch = module._malloc(SCRATCH_FLOATS * 4);
    if (!this.scratch) throw new Error("waifu-navigation: scratch allocation failed");
  }

  /** WASM memory in use (bytes): the high-water mark, since wasm memory never shrinks. */
  get memoryBytes(): number {
    return this.module.HEAPF32.buffer.byteLength;
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  /** Frees the scratch region (idempotent); later region use throws. */
  dispose(): void {
    if (this.disposed) return;
    this.module._free(this.scratch);
    this.disposed = true;
  }

  assertLive(): void {
    if (this.disposed) throw new Error("waifu-navigation: engine disposed");
  }

  /** Calls a shim function; a negative result throws NavigationInputError(operation). */
  call(operation: string, name: `rn_${string}`, ...args: number[]): number {
    const fn = this.module[`_${name}`];
    if (!fn) throw new Error(`waifu-navigation: the module has no ${name}`);
    const result = fn(...args);
    if (result < 0) throw new NavigationInputError(operation, result);
    return result;
  }

  /**
   * Runs `use` with a float region of at least `floats` (the scratch region when it fits, else a temporary one
   * freed afterwards); `use` gets the region's byte pointer.
   */
  withRegion<T>(floats: number, use: (pointer: number) => T): T {
    this.assertLive();
    if (floats <= SCRATCH_FLOATS) return use(this.scratch);
    const pointer = this.module._malloc(floats * 4);
    if (!pointer) throw new NavigationInputError("allocation", -7);
    try {
      return use(pointer);
    } finally {
      this.module._free(pointer);
    }
  }

  /** Writes floats at a byte pointer plus a float offset. */
  writeFloats(pointer: number, values: ArrayLike<number>, offset = 0): void {
    const heap = this.module.HEAPF32;
    const base = pointer / 4 + offset;
    if (values instanceof Float32Array) heap.set(values, base);
    else for (let i = 0; i < values.length; i++) heap[base + i] = values[i]!;
  }

  /** Writes 32-bit integers at a byte pointer plus an element offset (callers pass validated integers: HEAP32 truncates others, NaN to 0). */
  writeInts(pointer: number, values: ArrayLike<number>, offset = 0): void {
    const heap = this.module.HEAP32;
    const base = pointer / 4 + offset;
    if (values instanceof Int32Array) heap.set(values, base);
    else for (let i = 0; i < values.length; i++) heap[base + i] = values[i]!;
  }

  /** A copy of count floats at a byte pointer plus a float offset. */
  readFloats(pointer: number, count: number, offset = 0): Float32Array {
    const base = pointer / 4 + offset;
    return this.module.HEAPF32.slice(base, base + count);
  }

  /** One float at a byte pointer plus a float offset. */
  readFloat(pointer: number, offset = 0): number {
    return this.module.HEAPF32[pointer / 4 + offset]!;
  }
}
