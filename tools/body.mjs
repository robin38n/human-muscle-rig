import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export const root = join(dirname(fileURLToPath(import.meta.url)), "..");
export const BODIES = ["male", "female"];
export const body = process.env.PIPELINE_BODY || BODIES[0];
if (!BODIES.includes(body)) {
  console.error(`PIPELINE_BODY is ${body}: one of ${BODIES.join(", ")}`);
  process.exit(64);
}

export const filesOf = (id) => {
  const own = id === BODIES[0];
  return {
    name: own ? "human-muscle-rig" : `human-muscle-rig.${id}`,
    dist: own ? "unreleased/dist" : `unreleased/dist-${id}`,
    release: own ? "dist" : `dist-${id}`,
    build: own ? "build" : `build/${id}`,
  };
};
export function plain(file) {
  if (!/^\w[\w.-]*$/.test(file)) throw new Error(`${file} is no name of a file of this project`);
  return file;
}
export const motionOf = (id, released = false) =>
  join(root, "motion", released ? "released" : "", id === BODIES[0] ? "" : id);
export const PUBLIC_MOVES = BODIES.map((id) => motionOf(id)).join(delimiter);
export const { name, dist, build } = filesOf(body);
