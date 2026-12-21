// The body a tool works on: PIPELINE_BODY, which `pipeline --body` sets for what it starts (pipeline/paths.py), or the
// male one. Each body has folders and file names of its own.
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
export const { name, dist, build } = filesOf(body);
