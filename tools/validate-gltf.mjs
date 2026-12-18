// Run the Khronos glTF-Validator on one or more files. Exits non-zero on errors or warnings.
import { readFileSync } from "node:fs";
import validator from "gltf-validator";

const paths = process.argv.slice(2);
if (!paths.length) {
  console.error("usage: validate-gltf.mjs file.glb [file2.glb ...]");
  process.exit(64);
}
const reports = await Promise.all(
  paths.map(async (path) => ({
    path,
    report: await validator.validateBytes(new Uint8Array(readFileSync(path)), { maxIssues: 200 }),
  })),
);
let failed = false;
for (const { path, report } of reports) {
  const { numErrors, numWarnings, numInfos, numHints, messages } = report.issues;
  const info = report.info;
  console.log(
    `${path}: ${numErrors} errors, ${numWarnings} warnings, ${numInfos} infos, ${numHints} hints | ` +
      `${info.totalTriangleCount} triangles, ${info.totalVertexCount} vertices, ${info.drawCallCount} draw calls, ` +
      `${info.animationCount} animations, max influences ${info.maxInfluences}`,
  );
  for (const m of messages)
    console.log(`  [${["error", "warning", "info", "hint"][m.severity]}] ${m.code} ${m.pointer ?? ""}: ${m.message}`);
  if (numErrors + numWarnings > 0) failed = true;
}
process.exit(failed ? 1 : 0);
