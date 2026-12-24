import { type Side, axesOf } from "../engine/sight";
import type { Key } from "../i18n";

// The cube beside the figure that shows from which side it is seen, and is pressed or turned to see it from another
// (ui/ViewCube.svelte), as the view cube of CAD: A. Khan, I. Mordatch, G. Fitzmaurice, J. Matejka and G. Kurtenbach,
// "ViewCube: A 3D Orientation Indicator and Controller" (I3D 2008).

/**
 * A piece of the cube by where it lies on it, -1, 0 or 1 each way: to the figure's left, up, and to its front. The middle
 * of a face lies one way, an edge two, a corner three.
 */
export type Piece = readonly [left: number, up: number, front: number];

const { acos, atan2, hypot, round } = Math;
const degrees = (radians: number) => (radians * 180) / Math.PI;

// The pieces of a face, row by row, without the -0 that JavaScript would make of some.
const pieces = (at: (column: number, row: number) => Piece): Piece[] =>
  [-1, 0, 1].flatMap((row) => [-1, 0, 1].map((column) => at(column, row).map((v) => v || 0) as unknown as Piece));

/** The faces: the word on each, how CSS turns it there from the front, and its nine pieces, row by row. */
export const FACES: { id: string; label: Key; turn: string; pieces: Piece[] }[] = [
  { id: "front", label: "cubeFront", turn: "rotateY(0deg)", pieces: pieces((c, r) => [c, -r, 1]) },
  { id: "back", label: "cubeBack", turn: "rotateY(180deg)", pieces: pieces((c, r) => [-c, -r, -1]) },
  { id: "left", label: "cubeLeft", turn: "rotateY(90deg)", pieces: pieces((c, r) => [1, -r, -c]) },
  { id: "right", label: "cubeRight", turn: "rotateY(-90deg)", pieces: pieces((c, r) => [-1, -r, c]) },
  { id: "top", label: "cubeTop", turn: "rotateX(90deg)", pieces: pieces((c, r) => [c, 1, r]) },
  { id: "bottom", label: "cubeBottom", turn: "rotateX(-90deg)", pieces: pieces((c, r) => [c, -1, -r]) },
];

/** The middle piece of a face: the way it looks. */
export const middleOf = (face: { pieces: Piece[] }) => face.pieces[4];

/** How the cube lies as it is seen from a side, for CSS, whose y goes down. */
export function cubeTurn(side: Side): string {
  const { right, up, out } = axesOf(side);
  const columns = [
    [right.x, -up.x, out.x, 0],
    [-right.y, up.y, -out.y, 0],
    [right.z, -up.z, out.z, 0],
    [0, 0, 0, 1],
  ];
  return `matrix3d(${columns
    .flat()
    .map((v) => v.toFixed(5))
    .join()})`;
}

/** How much a piece faces whoever looks from a side: 1 straight on, below 0 from behind. */
export function facing(piece: Piece, side: Side): number {
  const { out } = axesOf(side);
  return (piece[0] * out.x + piece[1] * out.y + piece[2] * out.z) / hypot(...piece);
}

/**
 * The side a piece is pressed for, in degrees. From straight above and below the picture stays the way up it is, to the
 * nearest quarter of a turn.
 */
export function sideOf([left, up, front]: Piece, from: Side): { azimuth: number; elevation: number } {
  const level = hypot(left, front);
  const azimuth = level ? degrees(atan2(left, front)) : round(degrees(from.azimuth) / 90) * 90;
  return { azimuth, elevation: degrees(atan2(up, level)) };
}

const ALL = [...new Map(FACES.flatMap((f) => f.pieces).map((p) => [p.join(), p])).values()];
const NEAR = 9; // degrees within which a cube that is let go of goes to the side of a piece

/** The piece whose side is almost the one looked from, or null: where a turn by hand ends there. */
export function nearly(side: Side): Piece | null {
  const near = ALL.reduce((a, b) => (facing(b, side) > facing(a, side) ? b : a));
  return degrees(acos(Math.min(facing(near, side), 1))) < NEAR ? near : null;
}

/** The face beside the one that is seen most, to the left or the right of it in the picture, or over or under it. */
export function besideOf(side: Side, way: "left" | "right" | "up" | "down"): { azimuth: number; elevation: number } {
  const quarter = round(degrees(side.azimuth) / 90);
  const height = round(degrees(side.elevation) / 90); // -1 from below, 0, 1 from above
  if (way === "left" || way === "right") return { azimuth: (quarter + (way === "left" ? -1 : 1)) * 90, elevation: 0 };
  const up = way === "up" ? 1 : -1;
  if (!height) return { azimuth: quarter * 90, elevation: up * 90 };
  return { azimuth: (quarter + (up === height ? 2 : 0)) * 90, elevation: 0 }; // from above on over the head: the back
}

/** Whether a face is seen so straight on that those beside it are not. */
export const straightOn = (side: Side) => FACES.some((face) => facing(middleOf(face), side) > 0.985);
