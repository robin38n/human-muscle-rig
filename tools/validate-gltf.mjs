// Run the Khronos glTF-Validator on a file. Exits non-zero on errors or warnings.
import { readFileSync } from "node:fs";
import validator from "gltf-validator";

const path = process.argv[2];
if (!path) {
  console.error("usage: validate-gltf.mjs file.glb");
  process.exit(64);
}
const report = await validator.validateBytes(new Uint8Array(readFileSync(path)), { maxIssues: 200 });
const { numErrors, numWarnings, numInfos, numHints, messages } = report.issues;
const info = report.info;
console.log(
  `${path}: ${numErrors} errors, ${numWarnings} warnings, ${numInfos} infos, ${numHints} hints | ` +
    `${info.totalTriangleCount} triangles, ${info.totalVertexCount} vertices, ${info.drawCallCount} draw calls, ` +
    `${info.animationCount} animations, max influences ${info.maxInfluences}`,
);
for (const m of messages)
  console.log(`  [${["error", "warning", "info", "hint"][m.severity]}] ${m.code} ${m.pointer ?? ""}: ${m.message}`);
process.exit(numErrors + numWarnings > 0 ? 1 : 0);
