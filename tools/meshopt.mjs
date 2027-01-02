import { createRequire } from "node:module";

const library = createRequire(import.meta.resolve("@gltf-transform/cli"));
const { NodeIO, VertexLayout } = library("@gltf-transform/core");
const { ALL_EXTENSIONS } = library("@gltf-transform/extensions");
const { quantize, reorder } = library("@gltf-transform/functions");
const { MeshoptEncoder: encoder } = library("meshoptimizer");

const extension = "EXT_meshopt_compression";
const shapeScale = 96;
const units = 16;
const perMetre = 65536;
const inFile = 32;

function reversed(indices) {
  const a = indices.getArray().slice();
  for (let i = 0; i < a.length; i += 3) [a[i + 1], a[i + 2]] = [a[i + 2], a[i + 1]];
  return indices.clone().setArray(a);
}

function mirrors(a, b) {
  const key = (i, j, k) => (i < j && i < k ? [i, j, k] : j < k ? [j, k, i] : [k, i, j]).join();
  const own = new Set();
  for (let i = 0; i < a.length; i += 3) own.add(key(a[i], a[i + 1], a[i + 2]));
  let same = a.length === b.length;
  for (let i = 0; same && i < b.length; i += 3) same = own.has(key(b[i], b[i + 2], b[i + 1]));
  return same;
}

async function order(doc) {
  const seen = new Map(),
    reflected = [];
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const p of mesh.listPrimitives()) {
      if (!p.listTargets().length) continue;
      for (const t of p.listTargets()) for (const attr of t.listAttributes()) attr.setSparse(false);
      const points = p.getAttribute("POSITION"),
        other = seen.get(points);
      if (!other) {
        seen.set(points, p.getIndices());
        continue;
      }
      if (mirrors(other.getArray(), p.getIndices().getArray())) {
        p.setIndices(other);
        reflected.push(p);
      }
    }
  }
  await doc.transform(reorder({ encoder, target: "size" }));
  for (const p of reflected) p.setIndices(reversed(p.getIndices()));
}

function scale(root) {
  const done = new Set();
  function change(attr, fn) {
    if (done.has(attr)) return;
    done.add(attr);
    attr.setArray(attr.getArray().map(fn));
  }
  for (const node of root.listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    for (const p of mesh.listPrimitives()) {
      const targets = p.listTargets();
      const steps = targets.length ? perMetre / inFile : perMetre;
      change(p.getAttribute("POSITION"), (x) => (Math.round(x * steps) / steps) * (targets.length ? units : 1));
      if (!targets.length) continue;
      mesh.setExtras({ ...mesh.getExtras(), shapeScale });
      change(node.getSkin().getInverseBindMatrices(), (x, i) => (i % 16 < 12 ? x / units : x));
      for (const t of targets) {
        change(t.getAttribute("POSITION"), (x) => Math.round((x * units) / shapeScale));
        change(t.getAttribute("NORMAL"), (x) => Math.round(x / shapeScale));
      }
    }
  }
  for (const clip of root.listAnimations()) {
    for (const channel of clip.listChannels()) {
      if (channel.getTargetPath() === "weights") change(channel.getSampler().getOutput(), (x) => x * shapeScale);
    }
  }
}

function exponential(bytes, bits) {
  const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  const words = Int32Array.from(values, (x) => {
    const n = Math.round(x * 2 ** bits);
    if (Math.abs(n) >= 2 ** 23) throw new RangeError(`meshopt: ${x} does not fit at ${bits} fractional bits`);
    return (-bits << 24) | (n & 0xffffff);
  });
  return new Uint8Array(words.buffer);
}

function groupsOf(g) {
  const kind = new Map(),
    bits = new Map(),
    groups = new Map();
  for (const mesh of g.meshes) {
    for (const p of mesh.primitives) {
      kind.set(p.indices, g.accessors[p.indices].componentType === 5125 ? "wide" : "short");
      bits.set(
        g.accessors[p.attributes.POSITION].bufferView,
        Math.log2(p.targets ? perMetre / inFile / units : perMetre),
      );
      for (const target of p.targets ?? []) for (const i of Object.values(target)) kind.set(i, "moves");
    }
  }
  for (const clip of g.animations ?? []) {
    for (const channel of clip.channels) {
      const sampler = clip.samplers[channel.sampler];
      kind.set(sampler.input, "time");
      kind.set(sampler.output, channel.target.path);
    }
  }
  for (const [i, a] of g.accessors.entries()) {
    const key = kind.get(i) ?? a.bufferView;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(a);
  }
  return { groups, bits };
}

class RigIO extends NodeIO {
  async writeJSON(doc, options) {
    const data = await super.writeJSON(doc, options);
    const { json: g, resources } = data;
    const { groups, bits } = groupsOf(g);
    const old = g.bufferViews,
      raw = resources["@glb.bin"],
      chunks = [];
    let total = 0,
      fallback = 0;
    function append(bytes) {
      const start = total,
        padding = -bytes.length & 3;
      chunks.push(bytes, Buffer.alloc(padding));
      total += bytes.length + padding;
      return start;
    }
    const slice = (b) => raw.subarray(b.byteOffset, b.byteOffset + b.byteLength);
    g.bufferViews = [];
    for (const image of g.images ?? []) {
      const bytes = slice(old[image.bufferView]);
      image.bufferView = g.bufferViews.length;
      g.bufferViews.push({ buffer: 0, byteOffset: append(bytes), byteLength: bytes.length });
    }
    for (const [key, attrs] of groups) {
      const first = old[attrs[0].bufferView];
      const { target } = first;
      const faces = target === 34963;
      const stride =
        { translation: 12, rotation: 16, time: 4, weights: 4, moves: 8, wide: 4, short: 2 }[key] ??
        first.byteStride ??
        4;
      const precision = bits.get(key) ?? { rotation: 17, translation: 20, weights: 10 }[key];
      let bytes = slice(first);
      if (typeof key === "string") {
        let offset = 0;
        bytes = Buffer.concat(
          attrs.map((a) => {
            const start = a.byteOffset ?? 0;
            a.byteOffset = offset;
            offset += a.count * stride;
            return slice(old[a.bufferView]).subarray(start, start + a.count * stride);
          }),
        );
      }
      if (precision) bytes = exponential(bytes, precision);
      const count = bytes.length / stride;
      const packed = faces
        ? encoder.encodeIndexBuffer(bytes, count, stride)
        : encoder.encodeVertexBufferLevel(bytes, count, stride, 3, 0);
      const view = {
        buffer: 0,
        byteOffset: append(packed),
        byteLength: packed.length,
        byteStride: stride,
        count,
        mode: faces ? "TRIANGLES" : "ATTRIBUTES",
        filter: precision ? "EXPONENTIAL" : undefined,
      };
      for (const a of attrs) a.bufferView = g.bufferViews.length;
      g.bufferViews.push({
        buffer: 1,
        byteOffset: fallback,
        byteLength: bytes.length,
        target,
        byteStride: target === 34962 ? stride : undefined,
        extensions: { [extension]: view },
      });
      fallback += (bytes.length + 3) & ~3;
    }
    resources["@glb.bin"] = Buffer.concat(chunks);
    g.buffers = [{ byteLength: total }, { byteLength: fallback, extensions: { [extension]: { fallback: true } } }];
    (g.extensionsUsed ??= []).push(extension);
    (g.extensionsRequired ??= []).push(extension);
    return data;
  }
}

await encoder.ready;
const io = new RigIO().registerExtensions(ALL_EXTENSIONS).setVertexLayout(VertexLayout.SEPARATE);
const doc = await io.read(process.argv[2]);
await order(doc);
await doc.transform(
  quantize({ pattern: /^TEXCOORD/, patternTargets: /^$/, normalizeWeights: false, quantizeTexcoord: 16 }),
);
scale(doc.getRoot());
await io.write(process.argv[3], doc);
