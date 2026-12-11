/**
 * The Recast/Detour WASM module. This and navmesh.ts are the only code that talks to the native API
 * (native/rn_recast.cpp); callers work with numbers, typed arrays and string obstacle ids.
 *
 * Boundary contract: every value passed in is validated by the native shim (finite numbers, ranges, counts,
 * shape records, handles) and a rejection throws a NavigationInputError here. Nothing reaches Recast or
 * Detour unchecked: their release builds do not check input.
 *
 * Memory: the engine owns one scratch region in WASM memory (allocated once). Calls copy their inputs into
 * it and results out of it; inputs larger than the scratch (floor meshes, big batches) take a temporary
 * region freed before the call returns. The heap views are re-read on every call, because memory growth
 * replaces the buffer.
 */
import createRecastModule, { type RecastModule } from "../wasm/recast.mjs";
import { NavMesh, type NavMeshConfig } from "./navmesh.js";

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

export type WasmSource = BufferSource | Response | PromiseLike<Response | BufferSource>;

export interface LoadNavigationEngineOptions {
  /** The module bytes or response (wasm/recast.wasm, served by your bundler), or a function returning them. */
  wasm: WasmSource | (() => WasmSource);
}

async function instantiate(source: WasmSource, imports: WebAssembly.Imports): Promise<WebAssembly.WebAssemblyInstantiatedSource> {
  const resolved = await source;
  if (typeof Response !== "undefined" && resolved instanceof Response) {
    if (!resolved.ok) throw new Error(`waifu-navigation: wasm fetch failed (${resolved.status} ${resolved.url})`);
    if (typeof WebAssembly.instantiateStreaming === "function" && resolved.headers.get("content-type")?.startsWith("application/wasm")) {
      return WebAssembly.instantiateStreaming(resolved, imports);
    }
    return WebAssembly.instantiate(await resolved.arrayBuffer(), imports);
  }
  return WebAssembly.instantiate(resolved as BufferSource, imports);
}

/** Loads and instantiates the module once; navmeshes are created from the returned engine. */
export async function loadNavigationEngine(options: LoadNavigationEngineOptions): Promise<NavigationEngine> {
  const started = performance.now();
  const source = typeof options.wasm === "function" ? options.wasm() : options.wasm;
  // A failed instantiation rejects the load. The loader's receive callback is never called with a failure:
  // Emscripten would read exports from it and throw inside our handler, leaving the load pending forever.
  let rejectLoad: (error: unknown) => void = () => {};
  const failed = new Promise<never>((_, reject) => {
    rejectLoad = reject;
  });
  const module = await Promise.race([
    createRecastModule({
      instantiateWasm(imports, receive) {
        instantiate(source, imports).then((result) => receive(result.instance, result.module), rejectLoad);
        return {};
      },
      printErr: (text) => console.warn("[recast]", text)
    }),
    failed
  ]);
  return new NavigationEngine(module, performance.now() - started);
}

/** Floats in the engine's scratch region (256 KiB). */
const SCRATCH_FLOATS = 65536;

export class NavigationEngine {
  private readonly scratch: number;
  private disposed = false;
  private readonly meshes = new Set<NavMesh>();

  constructor(
    private readonly module: RecastModule,
    /** Fetch + compile + instantiate time (ms). */
    readonly loadMs: number
  ) {
    this.scratch = module._malloc(SCRATCH_FLOATS * 4);
    if (!this.scratch) throw new Error("waifu-navigation: scratch allocation failed");
  }

  /** WASM memory in use (bytes): the high-water mark, since wasm memory never shrinks. */
  get memoryBytes(): number {
    return this.module.HEAPF32.buffer.byteLength;
  }

  get navMeshCount(): number {
    return this.meshes.size;
  }

  /** A new, empty navmesh (set its floor and obstacles; it builds on the first query or `build()`). */
  createNavMesh(config: NavMeshConfig = {}): NavMesh {
    this.assertLive();
    const mesh = new NavMesh(this, config, () => this.meshes.delete(mesh));
    this.meshes.add(mesh);
    return mesh;
  }

  /** Destroys every navmesh and frees the scratch region (the module stays loaded for the page). */
  dispose(): void {
    if (this.disposed) return;
    for (const mesh of [...this.meshes]) mesh.dispose();
    this.module._free(this.scratch);
    this.disposed = true;
  }

  /** @internal */
  assertLive(): void {
    if (this.disposed) throw new Error("waifu-navigation: engine disposed");
  }

  /** @internal Calls a shim function; a negative result throws NavigationInputError(operation). */
  call(operation: string, name: `rn_${string}`, ...args: number[]): number {
    const fn = this.module[`_${name}`];
    if (!fn) throw new Error(`waifu-navigation: the module has no ${name}`);
    const result = fn(...args);
    if (result < 0) throw new NavigationInputError(operation, result);
    return result;
  }

  /**
   * @internal Runs `use` with a float region of at least `floats` (the scratch region when it fits, else a
   * temporary one freed afterwards); `use` gets the region's byte pointer.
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

  /** @internal Writes floats at a byte pointer plus a float offset. */
  writeFloats(pointer: number, values: ArrayLike<number>, offset = 0): void {
    const heap = this.module.HEAPF32;
    const base = pointer / 4 + offset;
    if (values instanceof Float32Array) heap.set(values, base);
    else for (let i = 0; i < values.length; i++) heap[base + i] = values[i]!;
  }

  /** @internal Writes 32-bit integers at a byte pointer plus an element offset (non-integers are sent as NaN-free truncations by the caller's validation). */
  writeInts(pointer: number, values: ArrayLike<number>, offset = 0): void {
    const heap = this.module.HEAP32;
    const base = pointer / 4 + offset;
    if (values instanceof Int32Array) heap.set(values, base);
    else for (let i = 0; i < values.length; i++) heap[base + i] = values[i]!;
  }

  /** @internal A copy of count floats at a byte pointer plus a float offset. */
  readFloats(pointer: number, count: number, offset = 0): Float32Array {
    const base = pointer / 4 + offset;
    return this.module.HEAPF32.slice(base, base + count);
  }

  /** @internal One float at a byte pointer plus a float offset. */
  readFloat(pointer: number, offset = 0): number {
    return this.module.HEAPF32[pointer / 4 + offset]!;
  }
}
