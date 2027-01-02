import { readFileSync } from "node:fs";
import validator from "gltf-validator";

const paths = process.argv.slice(2);
if (!paths.length) {
  console.error("usage: validate-gltf.mjs file.glb [file2.glb ...]");
  process.exit(64);
}
const KINDS = ["error", "warning", "info", "hint"];
const problemOf = (problem) => `no glTF that can be read: ${problem?.message ?? problem}`;

async function validated(path) {
  const { issues, info } = await validator.validateBytes(new Uint8Array(readFileSync(path)), { maxIssues: 200 });
  const { numErrors, numWarnings, numInfos, numHints, messages } = issues;
  const counted = `${numErrors} errors, ${numWarnings} warnings, ${numInfos} infos, ${numHints} hints`;
  const drawn =
    info &&
    `${info.totalTriangleCount} triangles, ${info.totalVertexCount} vertices, ${info.drawCallCount} draw calls, ` +
      `${info.animationCount} animations, max influences ${info.maxInfluences}`;
  const lines = messages.map((m) => `  [${KINDS[m.severity]}] ${m.code} ${m.pointer ?? ""}: ${m.message}`);
  return { said: [[counted, drawn].filter(Boolean).join(" | "), ...lines], valid: !(numErrors + numWarnings) };
}

const found = await Promise.all(
  paths.map((path) => validated(path).catch((problem) => ({ said: [problemOf(problem)], valid: false }))),
);
found.forEach(({ said }, i) => console.log(`${paths[i]}: ${said.join("\n")}`));
process.exit(found.every(({ valid }) => valid) ? 0 : 1);
