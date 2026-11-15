// Interface texts in English and German. Names of structures and groups come from the metadata.
import type { Lang } from "./engine/meta";

type Texts = Record<string, readonly [en: string, de: string]>;

const UI = {
  normal: ["Normal", "Normal"],
  xray: ["X-ray", "Röntgen"],
  isolate: ["Isolate", "Isoliert"],
  opacity: ["Opacity", "Deckkraft"],
  layers: ["Layers", "Ebenen"],
  resetView: ["Reset view", "Ansicht zurücksetzen"],
  muscles: ["Muscles", "Muskeln"],
  poses: ["Poses", "Posen"],
  moves: ["Moves", "Bewegungen"],
  debug: ["Debug", "Debug"],
  search: ["Search muscles, bones, tendons", "Muskeln, Knochen, Sehnen suchen"],
  noMatches: ["No matches", "Keine Treffer"],
  selected: ["Selected", "Ausgewählt"],
  clear: ["Clear", "Leeren"],
  remove: ["Remove", "Entfernen"],
  showStructures: ["Show structures", "Strukturen zeigen"],
  pickHint: ["Click the figure to select a structure.", "Klick auf die Figur wählt eine Struktur."],
  editPose: ["Edit pose", "Pose bearbeiten"],
  editHint: [
    "Drag a dot to move the joint. Click a dot for its rotations.",
    "Punkt ziehen bewegt das Gelenk. Klick auf einen Punkt zeigt seine Drehungen.",
  ],
  copyAngles: ["Copy angles", "Winkel kopieren"],
  copied: ["Copied", "Kopiert"],
  copyFailed: ["Select the text below and copy it", "Text unten markieren und kopieren"],
  custom: ["Own pose", "Eigene Pose"],
  play: ["Play", "Abspielen"],
  pause: ["Pause", "Pause"],
  loop: ["Loop", "Schleife"],
  speed: ["Speed", "Tempo"],
  close: ["Close", "Schließen"],
  grip: ["Grip", "Faust"],
  wholeFigure: ["Whole figure", "Ganze Figur"],
  seconds: ["s", "s"],
  debugIntro: [
    "Copies everything needed to rebuild this view: pose, camera, mode, layers, selection and marked points. Paste it into the chat to report a flaw.",
    "Kopiert alles, um diese Ansicht nachzubauen: Pose, Kamera, Modus, Ebenen, Auswahl und markierte Punkte. Zum Melden eines Fehlers in den Chat einfügen.",
  ],
  copyState: ["Copy state", "Zustand kopieren"],
  markPoints: ["Mark points on click", "Punkte per Klick markieren"],
  markHint: [
    "Clicks on the figure mark a point instead of selecting.",
    "Klicks auf die Figur markieren einen Punkt, statt auszuwählen.",
  ],
  clearMarks: ["Clear marks", "Markierungen löschen"],
  noMarks: ["No marked points", "Keine markierten Punkte"],
} as const satisfies Texts;

export type Key = keyof typeof UI;

export const t = (lang: Lang, key: Key) => UI[key][lang === "en" ? 0 : 1];

const LAYERS: Texts = {
  muscles: ["Muscles", "Muskeln"],
  bones: ["Bones", "Knochen"],
  connective: ["Tendons and fasciae", "Sehnen und Faszien"],
  shell: ["Head", "Kopf"],
};

const REGIONS: Texts = {
  upper_body: ["Upper body", "Oberkörper"],
  core: ["Core", "Rumpf"],
  lower_body: ["Lower body", "Unterkörper"],
  whole_body: ["Whole body", "Ganzer Körper"],
};

const POSES: Texts = {
  rest: ["Rest pose", "Grundstellung"],
  stand: ["Standing", "Stand"],
  supine_rest: ["Lying on the back", "Rückenlage"],
  crunch_top: ["Crunch, top", "Crunch, oben"],
  side_bend_left: ["Side bend left", "Seitneigung links"],
  side_bend_right: ["Side bend right", "Seitneigung rechts"],
  jack_out: ["Jumping jack, open", "Hampelmann, offen"],
  arms_overhead: ["Arms overhead", "Arme über Kopf"],
  t_pose: ["T-pose", "T-Pose"],
  handstand: ["Handstand", "Handstand"],
  planche: ["Planche", "Planche"],
  human_flag: ["Human flag", "Menschliche Fahne"],
  front_split: ["Front split", "Spagat"],
  side_split: ["Side split", "Seitspagat"],
  pancake: ["Pancake", "Pancake"],
  deep_lunge: ["Deep lunge", "Tiefer Ausfallschritt"],
};

const CLIPS: Texts = {
  crunch: ["Crunch", "Crunch"],
  side_bend: ["Side bend", "Seitneigung"],
  jumping_jack: ["Jumping jack", "Hampelmann"],
};

const PARTS: Texts = {
  head: ["Head", "Kopf"],
  neck: ["Neck", "Hals"],
  chest: ["Chest", "Brustkorb"],
  pelvis: ["Pelvis", "Becken"],
  shoulder: ["Shoulder", "Schulter"],
  elbow: ["Elbow", "Ellenbogen"],
  wrist: ["Wrist", "Handgelenk"],
  hip: ["Hip", "Hüfte"],
  knee: ["Knee", "Knie"],
  ankle: ["Ankle", "Sprunggelenk"],
  toes: ["Toes", "Zehen"],
};

const DOFS: Texts = {
  flexion: ["Flexion", "Beugung"],
  side_bend: ["Side bend", "Seitneigung"],
  rotation: ["Rotation", "Drehung"],
  abduction: ["Abduction", "Abspreizung"],
  protraction: ["Protraction", "Vorschub"],
  elevation: ["Elevation", "Hebung"],
  upward: ["Upward rotation", "Aufwärtsdrehung"],
  supination: ["Supination", "Supination"],
  deviation: ["Deviation", "Seitabweichung"],
  dorsiflexion: ["Dorsiflexion", "Dorsalextension"],
  inversion: ["Inversion", "Inversion"],
  extension: ["Extension", "Streckung"],
};

const SIDES: Texts = { r: ["right", "rechts"], l: ["left", "links"] };

/** `side_bend_left` → `Side bend left`, for names no table knows yet. */
export const fallback = (id: string) => id.charAt(0).toUpperCase() + id.slice(1).replaceAll("_", " ");

const from = (table: Texts) => (lang: Lang, id: string) => table[id]?.[lang === "en" ? 0 : 1] ?? fallback(id);

export const layerName = from(LAYERS);
export const regionName = from(REGIONS);
export const poseName = from(POSES);
export const clipName = from(CLIPS);
export const dofName = from(DOFS);

export function partName(lang: Lang, part: string, side?: string) {
  const name = from(PARTS)(lang, part);
  return side ? `${name} (${from(SIDES)(lang, side)})` : name;
}

/** Every table, for the completeness test. */
export const TABLES = { UI, LAYERS, REGIONS, POSES, CLIPS, PARTS, DOFS, SIDES };
