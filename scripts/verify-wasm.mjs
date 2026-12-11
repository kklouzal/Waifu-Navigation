// Verifies the committed WASM modules and loader against wasm/SHA256SUMS (written by build-wasm.sh).
import console from "node:console";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import process from "node:process";
import { fileURLToPath, URL } from "node:url";

const dir = fileURLToPath(new URL("../wasm/", import.meta.url));
const lines = readFileSync(`${dir}SHA256SUMS`, "utf8").trim().split("\n");
let failed = 0;
for (const line of lines) {
  const [expected, name] = line.split(/\s+/);
  const actual = createHash("sha256").update(readFileSync(dir + name)).digest("hex");
  if (actual !== expected) {
    console.error(`checksum mismatch: wasm/${name}`);
    failed++;
  }
}
if (failed) process.exit(1);
console.log(`wasm checksums ok (${lines.length} files)`);
