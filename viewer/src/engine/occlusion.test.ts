import * as THREE from "three";
import { expect, it } from "vitest";
import { litAsItsFront } from "./model";
import { shade, shaded } from "./occluded";
import { createOcclusion } from "./occlusion";

// The renderer as the shade uses it; there is no GPU here.
function made() {
  let [target, alpha] = [null as THREE.WebGLRenderTarget | null, 1];
  const color = new THREE.Color(0x123456);
  const drawn: { size: number[]; material: unknown; layers: number; background: unknown }[] = [];
  const compiled: { target: unknown; skinned: boolean }[] = [];
  const renderer = {
    compile: (object: THREE.Object3D) => compiled.push({ target, skinned: object instanceof THREE.SkinnedMesh }),
    getClearAlpha: () => alpha,
    getClearColor: (to: THREE.Color) => to.copy(color),
    setClearColor: (to: THREE.ColorRepresentation, a: number) => (color.set(to), (alpha = a)),
    setRenderTarget: (to: THREE.WebGLRenderTarget | null) => (target = to),
    render: (scene: THREE.Scene, eye: THREE.Camera) =>
      drawn.push({
        ...{ size: [target!.width, target!.height], material: scene.overrideMaterial },
        ...{ layers: eye.layers.mask, background: scene.background },
      }),
  };
  const occlusion = createOcclusion(renderer as never);
  return { occlusion, drawn, compiled, state: () => ({ target, alpha, color: color.getHex() }) };
}

const camera = () => {
  const camera = new THREE.PerspectiveCamera(35, 1.25, 0.05, 50);
  camera.layers.enable(1);
  return camera;
};

it("has its programs made before it draws: for the figure, the equipment and what is worked out", () => {
  const { compiled, drawn, state } = made();
  expect(compiled.map(({ skinned }) => skinned)).toEqual([true, false, false, false, false]);
  expect(compiled.every(({ target }) => target)).toBe(true); // as for a picture, not for the canvas
  expect([drawn, state().target]).toEqual([[], null]);
});

it("draws the figure without wall, floor and marks, and leaves scene, camera and renderer as they were", () => {
  const { occlusion, drawn, state } = made();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const { background } = scene;
  const eye = camera();
  occlusion.draw(scene, eye, new THREE.Vector4(0, 0, 1000, 800), 1);
  expect(drawn[0]).toMatchObject({ size: [1000, 800], layers: 1, background: null });
  expect(drawn[0].material).toBeInstanceOf(THREE.ShaderMaterial);
  expect(drawn.slice(1).map(({ size }) => size)).toEqual([[250, 200], [1000, 800], [1000, 800], [1000, 800]]); // prettier-ignore
  expect([scene.background, scene.overrideMaterial, eye.layers.mask]).toEqual([background, null, camera().layers.mask]);
  expect(state()).toEqual({ target: null, alpha: 1, color: 0x123456 });
});

it("tells the materials where its pixels lie on the canvas, of a pane that is no whole number of them too", () => {
  const { occlusion, drawn } = made();
  occlusion.draw(new THREE.Scene(), camera(), new THREE.Vector4(501, 0, 501, 801), 2);
  expect(drawn[0].size).toEqual([251, 401]);
  expect(shade.shadeOn.value).toBe(1);
  const { x, y, z, w } = shade.shadePane.value;
  expect([x, y]).toEqual([501, 0]);
  expect([501 * z, 801 * w]).toEqual([expect.closeTo(251), expect.closeTo(401)]); // corner to corner
});

it("turns the depth of a pixel into metres, with perspective and without", () => {
  const { occlusion } = made();
  for (const eye of [camera(), new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 50)]) {
    occlusion.draw(new THREE.Scene(), eye, new THREE.Vector4(0, 0, 100, 100), 1);
    const { x, y, z, w } = shade.shadeLens.value;
    const ndc = new THREE.Vector3(0.1, 0.2, -2.5).applyMatrix4(eye.projectionMatrix).z;
    expect((y - ndc * w) / (ndc * z - x)).toBeCloseTo(-2.5); // as METRES has it
  }
});

it("goes by what an object is drawn with: seen through, it hides nothing, and what is cut out is not there", () => {
  const { occlusion, drawn } = made();
  occlusion.draw(new THREE.Scene(), camera(), new THREE.Vector4(0, 0, 100, 100), 1);
  const tells = drawn[0].material as THREE.ShaderMaterial;
  const told = (material: THREE.Material) => {
    tells.onBeforeRender(null!, null!, null!, null!, new THREE.Mesh(undefined, material) as never, null!);
    return [tells.uniforms.solid.value, tells.uniforms.cut.value, tells.side];
  };
  expect(told(new THREE.MeshStandardMaterial())).toEqual([1, 0, THREE.FrontSide]);
  expect(told(new THREE.MeshStandardMaterial({ alphaTest: 0.5, side: THREE.DoubleSide }))).toEqual([1, 1, THREE.DoubleSide]); // prettier-ignore
  expect(told(new THREE.MeshStandardMaterial({ transparent: true, depthWrite: false }))).toEqual([0, 0, THREE.FrontSide]); // prettier-ignore
  expect(told(new THREE.MeshBasicMaterial({ colorWrite: false }))).toEqual([0, 0, THREE.FrontSide]);
});

it("is read by the materials in place of the baked shade, whatever else they change of three.js's program", () => {
  const { fragmentShader } = THREE.ShaderLib.standard;
  for (const own of [undefined, litAsItsFront]) {
    const material = new THREE.MeshStandardMaterial();
    if (own) material.onBeforeCompile = own;
    shaded(material);
    const program = { uniforms: {} as Record<string, unknown>, vertexShader: "", fragmentShader };
    material.onBeforeCompile(program as never, null!);
    expect(program.uniforms).toMatchObject(shade);
    expect(program.fragmentShader).toContain("float shadeHere(");
    expect(program.fragmentShader).toContain("texture2D( map, cell )");
    expect(program.fragmentShader).not.toContain("#include <map_fragment>");
    expect(program.fragmentShader.includes("#include <normal_fragment_begin>")).toBe(!own);
  }
  const [one, other] = [new THREE.MeshStandardMaterial(), new THREE.MeshStandardMaterial()];
  other.onBeforeCompile = litAsItsFront;
  for (const material of [one, other]) shaded(material);
  expect(one.customProgramCacheKey()).not.toBe(other.customProgramCacheKey()); // or they would share one program
});
