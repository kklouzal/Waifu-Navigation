/**
 * The navigation engine: loads the Recast/Detour WASM module once and creates navmeshes on it. The module's
 * calls, heap access, error codes and limits are in native.ts; navmesh.ts holds the navmesh and its queries.
 */
import createRecastModule, { type RecastModule } from "../wasm/recast.mjs";
import { NativeShim } from "./native.js";
import { NavMesh, type NavMeshConfig } from "./navmesh.js";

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

export class NavigationEngine {
  private readonly native: NativeShim;
  private readonly meshes = new Set<NavMesh>();

  constructor(
    module: RecastModule,
    /** Fetch + compile + instantiate time (ms). */
    readonly loadMs: number
  ) {
    this.native = new NativeShim(module);
  }

  /** WASM memory in use (bytes): the high-water mark, since wasm memory never shrinks. */
  get memoryBytes(): number {
    return this.native.memoryBytes;
  }

  get navMeshCount(): number {
    return this.meshes.size;
  }

  /** A new, empty navmesh (set its floor and obstacles; it builds on the first query or `build()`). */
  createNavMesh(config: NavMeshConfig = {}): NavMesh {
    this.native.assertLive();
    const mesh = new NavMesh(this.native, config, () => this.meshes.delete(mesh));
    this.meshes.add(mesh);
    return mesh;
  }

  /** Destroys every navmesh and frees the scratch region (the module stays loaded for the page). */
  dispose(): void {
    if (this.native.isDisposed) return;
    for (const mesh of [...this.meshes]) mesh.dispose();
    this.native.dispose();
  }
}
