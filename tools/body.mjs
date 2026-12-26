// The body a tool works on: PIPELINE_BODY, which `pipeline --body` sets for what it starts (pipeline/paths.py), or the
// male one. Each body has folders and file names of its own.
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

/** The repository. */
export const root = join(dirname(fileURLToPath(import.meta.url)), "..");
export const BODIES = ["male", "female"];
export const body = process.env.PIPELINE_BODY || BODIES[0];
if (!BODIES.includes(body)) {
  console.error(`PIPELINE_BODY is ${body}: one of ${BODIES.join(", ")}`);
  process.exit(64);
}

/** What every file of a body's release is named by, the folders it is built in and the one its last release lies in,
 * relative to the repository: the build never writes the release folders at the top (pipeline/paths.py). */
export const filesOf = (id) => {
  const own = id === BODIES[0];
  return {
    name: own ? "human-muscle-rig" : `human-muscle-rig.${id}`,
    dist: own ? "unreleased/dist" : `unreleased/dist-${id}`,
    release: own ? "dist" : `dist-${id}`,
    build: own ? "build" : `build/${id}`,
  };
};
/** The folder of the repository's motion files as a body plays them, another body than the male one carried: those for the
 * model built here, or those for the last `released` one, kept while its skeleton is another. */
export const motionOf = (id, released = false) =>
  join(root, "motion", released ? "released" : "", id === BODIES[0] ? "" : id);
/** The repository's own moves, those online, as VIEWER_LIBRARY names them for a tool that leaves out a library which the
 * checkout links: set it before the viewer is built. */
export const PUBLIC_MOVES = BODIES.map((id) => motionOf(id)).join(delimiter);
export const { name, dist, build } = filesOf(body);
