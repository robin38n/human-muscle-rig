// Interface texts in English and German. Names of structures and groups come from the metadata.
import { nameOf } from "./debug";
import type { Breach } from "./engine/limits";
import type { Lang } from "./engine/meta";

type Texts = Record<string, readonly [en: string, de: string]>;

const UI = {
  // over the figure: the rail of tools, full screen
  tools: ["Tools", "Werkzeuge"],
  fullScreen: ["Full screen", "Vollbild"],
  fullScreenExit: ["Exit full screen", "Vollbild beenden"],
  sayFullScreen: ["Full screen on", "Vollbild an"],
  sayFullScreenLeft: ["Full screen off", "Vollbild aus"],
  viewMode: ["View mode", "Darstellung"],
  normal: ["Solid", "Deckend"],
  xray: ["X-ray", "Röntgen"],
  isolate: ["Isolate", "Isoliert"],
  opacity: ["Opacity", "Deckkraft"],
  clickSelects: ["Click selects", "Klick wählt"],
  tapSelects: ["Tap selects", "Tippen wählt"],
  pickBones: ["Bones", "Knochen"],
  pickAll: ["All layers", "Alle Ebenen"],
  pickSolidNote: [
    "Clicks select bones and what is already highlighted.",
    "Klicks wählen Knochen und bereits Hervorgehobenes.",
  ],
  pickSoftNote: [
    "Clicks select the frontmost structure, muscles and tendons included.",
    "Klicks wählen die vorderste Struktur, auch Muskeln und Sehnen.",
  ],
  layers: ["Layers", "Ebenen"],
  layersShown: ["{shown} of {total}", "{shown} von {total}"],
  head: ["Head shape", "Kopfform"],
  headFace: ["Face", "Gesicht"],
  headFaceNote: ["The muscles of the face and the eyes.", "Die Muskeln des Gesichts und die Augen."],
  headPlain: ["Neutral", "Neutral"],
  headPlainNote: ["A smooth head without a face.", "Ein glatter Kopf ohne Gesicht."],
  sex: ["Sex", "Geschlecht"],
  sexMale: ["Male", "Männlich"],
  sexFemale: ["Female", "Weiblich"],
  sexMaleNote: ["The male figure.", "Die männliche Figur."],
  sexFemaleNote: [
    "The female figure: the same structures in a woman's proportions.",
    "Die weibliche Figur: dieselben Strukturen in den Proportionen einer Frau.",
  ],
  sexCompare: ["Compare", "Vergleich"],
  sexCompareNote: [
    "Both figures next to each other, in the same pose and view: the male one first, the female one beside it.",
    "Beide Figuren nebeneinander, in derselben Haltung und Ansicht: zuerst die männliche, daneben die weibliche.",
  ],
  model: ["Model", "Modell"],
  modelFull: ["Full", "Voll"],
  modelLite: ["Lite", "Lite"],
  modelFullNote: [
    "The full model, with every layer and view mode.",
    "Das vollständige Modell mit allen Ebenen und Darstellungen.",
  ],
  modelLiteNote: [
    "The lighter model: one closed surface, in the solid view only.",
    "Das leichtere Modell: eine geschlossene Oberfläche, nur in der deckenden Darstellung.",
  ],
  modelCompare: ["Compare", "Vergleich"],
  modelCompareNote: [
    "Both models next to each other, in the same pose and view: the full one first, the lighter one beside it.",
    "Beide Modelle nebeneinander, in derselben Haltung und Ansicht: zuerst das vollständige, daneben das leichtere.",
  ],
  notOnLite: ["Not on the lighter model", "Nicht beim leichteren Modell"],
  notInCompare: ["Not in the comparison", "Nicht im Vergleich"],
  notInJoints: [
    "Not while Joints is open: there the pose is bent as it is written.",
    "Nicht, solange Gelenke offen ist: Dort wird die Pose bearbeitet, wie sie geschrieben ist.",
  ],
  notWithModels: ["Not while the models are compared", "Nicht, während die Modelle verglichen werden"],
  notWithSexes: ["Not while the sexes are compared", "Nicht, während die Geschlechter verglichen werden"],
  paneLoading: ["loading", "lädt"],
  paneLacks: ["not on this figure", "nicht bei dieser Figur"],
  otherSide: ["Other side", "Andere Seite"],
  otherSideNote: [
    "Shows the pose or clip mirrored: right and left change places.",
    "Zeigt die Haltung oder den Clip gespiegelt: Rechts und links tauschen die Plätze.",
  ],
  onOtherSide: ["{name}, other side", "{name}, andere Seite"],
  stretched: ["Stretched", "Gedehnt"],
  stretchedNote: [
    "Shows in blue the muscles and tendons that are {percent} % longer or more than in somebody standing at ease: the darker, the further.",
    "Zeigt in Blau die Muskeln und Sehnen, die um {percent} % oder mehr länger sind als im entspannten Stand: je dunkler, desto weiter.",
  ],
  inUse: ["In use", "Im Einsatz"],
  inUseNote: [
    "Shows how hard each muscle works to hold the pose or to make the movement: the stronger the colour, the harder. Worked out from the weight of the body, what it touches and how it moves; a load or a band in the hands is not counted.",
    "Zeigt, wie stark jeder Muskel arbeitet, um die Haltung zu halten oder die Bewegung zu machen: je kräftiger die Farbe, desto stärker. Berechnet aus dem Gewicht des Körpers, dem, was er berührt, und seiner Bewegung; ein Gewicht oder Band in den Händen zählt nicht mit.",
  ],
  inUseGivenNote: [
    "Shows the muscles the pose or clip names, by role: the stronger the colour, the harder they work, moment by moment where a clip says so.",
    "Zeigt die Muskeln, die die Haltung oder der Clip nennt, nach Rolle: je kräftiger die Farbe, desto stärker, von Moment zu Moment, wo ein Clip es angibt.",
  ],
  working: ["At work", "Arbeitet"],
  workEnds: ["Grey: at rest, dark: as hard as it can.", "Grau: in Ruhe, dunkel: so stark er kann."],
  falls: ["The body would fall.", "Der Körper würde fallen."],
  flies: ["The body is in the air.", "Der Körper ist in der Luft."],
  takes: [
    "Takes at least {times} times a trained person's strength.",
    "Braucht mindestens {times}‑mal die Kraft eines Trainierten.",
  ],
  workedOut: ["worked out", "berechnet"],
  asGiven: ["as the file gives it", "wie die Datei es angibt"],
  showGiven: ["Show the file's", "Die der Datei zeigen"],
  showWorkedOut: ["Work it out", "Berechnen"],
  deep: ["Deep muscles", "Tiefe Muskeln"],
  deepNote: [
    "Shows the deep muscles in use or highlighted through what covers them, or all deep muscles where none is.",
    "Zeigt die tiefen Muskeln, die im Einsatz oder hervorgehoben sind, durch das hindurch, was sie verdeckt; ist es keiner, dann alle.",
  ],
  deepInModes: ["X-ray and Isolate show them already", "Röntgen und Isoliert zeigen sie schon"],
  beneath: ["Beneath the surface: {names}.", "Unter der Oberfläche: {names}."],
  showBeneath: ["Show", "Zeigen"],
  legend: ["Legend", "Legende"],
  drives: ["Drives", "Bewegt"],
  assists: ["Assists", "Unterstützt"],
  holds: ["Holds", "Hält"],
  lightDark: ["Light: little, dark: hard.", "Hell: wenig, dunkel: stark."],
  lightDarkFar: ["Light: a little, dark: far.", "Hell: wenig, dunkel: weit."],
  lightDarkBoth: ["Light: little, dark: hard or far.", "Hell: wenig, dunkel: stark oder weit."],
  atWork: [
    "Grey: at rest. The stronger the colour, the harder the muscle works at this moment (estimated).",
    "Grau: in Ruhe. Je kräftiger die Farbe, desto stärker arbeitet der Muskel in diesem Moment (geschätzt).",
  ],
  noWork: [
    "No muscle has to work here: they let go. “Stretched” shows which ones lengthen.",
    "Hier muss kein Muskel arbeiten: Sie lassen los. „Gedehnt“ zeigt, welche länger werden.",
  ],
  noUse: [
    "No data on the muscles this pose or clip uses.",
    "Keine Angaben, welche Muskeln diese Haltung oder dieser Clip beansprucht.",
  ],
  noUseShort: ["no data", "keine Angaben"],
  resetView: ["Reset view", "Ansicht zurücksetzen"],
  // the camera: the View menu, the stage's keys and what the stage tells assistive technology (3.8-V8b)
  viewMenu: ["View", "Ansicht"],
  viewMenuNote: [
    "Turn, move, zoom and the views, by button or key; with perspective or without",
    "Drehen, Verschieben, Zoom und die Ansichten, per Knopf oder Taste; mit Perspektive oder ohne",
  ],
  // the ends of the model's axes beside the figure: the figure's own sides
  axisFront: ["Front", "Vorn"],
  axisBack: ["Back", "Hinten"],
  axisLeft: ["Left", "Links"],
  axisRight: ["Right", "Rechts"],
  axisTop: ["Top", "Oben"],
  axisBottom: ["Bottom", "Unten"],
  projection: ["Projection", "Projektion"],
  perspectiveNote: [
    "What is nearer looks larger, as to the eye.",
    "Was näher ist, erscheint größer, wie für das Auge.",
  ],
  parallel: ["Parallel", "Parallel"],
  parallelNote: [
    "As large at any depth, to compare lengths, as in a drawing.",
    "In jeder Tiefe gleich groß, um Längen zu vergleichen, wie in einer Zeichnung.",
  ],
  // the menu of what is under the pointer, and what was taken away
  highlightIt: ["Highlight", "Hervorheben"],
  unhighlightIt: ["Remove highlight", "Nicht mehr hervorheben"],
  comeToIt: ["Come close", "Heranholen"],
  hideIt: ["Hide", "Ausblenden"],
  isolateIt: ["Isolate", "Isolieren"],
  showIt: ["Show again", "Wieder einblenden"],
  showAll: ["Show all", "Alles einblenden"],
  isolated: ["Isolated", "Isoliert"],
  takenAway: ["Hidden", "Ausgeblendet"],
  aClick: ["Click", "Klick"],
  twoClicks: ["Double-click", "Doppelklick"],
  viewOrbit: ["Turn", "Drehen"],
  viewPan: ["Move", "Verschieben"],
  viewZoom: ["Zoom", "Zoom"],
  arrows: ["arrows", "Pfeile"],
  withArrows: ["{key} arrows", "{key} Pfeile"],
  orbitLeft: ["Turn the view left", "Ansicht nach links drehen"],
  orbitRight: ["Turn the view right", "Ansicht nach rechts drehen"],
  orbitUp: ["Turn the view up", "Ansicht nach oben drehen"],
  orbitDown: ["Turn the view down", "Ansicht nach unten drehen"],
  panLeft: ["Move the view left", "Ansicht nach links verschieben"],
  panRight: ["Move the view right", "Ansicht nach rechts verschieben"],
  panUp: ["Move the view up", "Ansicht nach oben verschieben"],
  panDown: ["Move the view down", "Ansicht nach unten verschieben"],
  zoomIn: ["Zoom in", "Vergrößern"],
  zoomOut: ["Zoom out", "Verkleinern"],
  viewFront: ["Front view", "Vorderansicht"],
  viewBack: ["Back view", "Rückansicht"],
  viewLeft: ["Left side", "Linke Seite"],
  viewRight: ["Right side", "Rechte Seite"],
  viewTop: ["Top view", "Draufsicht"],
  viewBottom: ["Bottom view", "Untersicht"],
  fit: ["Fit", "Einpassen"],
  fitNote: ["The whole figure, then what is highlighted", "Die ganze Figur, dann Hervorgehobenes"],
  keyFit: ["Fit: the whole figure, then what is highlighted", "Einpassen: die ganze Figur, dann Hervorgehobenes"],
  previousView: ["Previous view", "Vorige Ansicht"],
  resetAll: ["Reset all", "Alles zurücksetzen"],
  resetAllNote: [
    "The view and what is drawn as at the start; the pose or clip stays",
    "Ansicht und Darstellung wie zu Beginn; die Pose oder der Clip bleibt",
  ],
  scrollUse: ["Two-finger scroll", "Wischen mit zwei Fingern"],
  scrollTurn: ["Turn", "Drehen"],
  scrollZoom: ["Zoom", "Zoomen"],
  scrollNote: [
    "What scrolling on the figure does on a trackpad. With Shift it moves the picture; a pinch and a mouse wheel zoom.",
    "Was Wischen auf der Figur am Trackpad tut. Mit Umschalt verschiebt es das Bild; Auf- und Zuziehen und ein Mausrad zoomen.",
  ],
  stageLabel: ["Figure: {name}", "Figur: {name}"],
  stageRole: ["figure viewer", "Figurenansicht"],
  stageHelp: [
    "Page Up and Page Down step through the poses or clips of the list, but not while Joints is open; Space plays or pauses, comma and period step a frame, S shows the other side, H hides what is highlighted, I isolates it and leaves that again, Shift H shows all again, Escape leaves Isolate, then clears the highlight, question mark lists every key. Arrow keys turn the figure, Shift and arrow keys move the picture, plus and minus zoom, on while held. 1 to 6: front, back, left side, right side, top, bottom. 0 resets the view, F fits the figure, then what is highlighted, Shift Z goes back to the view before. R resets all but the pose or clip. The menu key opens the menu of what is highlighted. Tab leaves the figure.",
    "Bild auf und Bild ab wechseln Pose oder Clip der Liste, aber nicht, solange Gelenke offen ist; Leertaste spielt oder hält an, Komma und Punkt gehen ein Bild weiter, S zeigt die andere Seite, H blendet Hervorgehobenes aus, I isoliert es und hebt das wieder auf, Umschalt H blendet alles wieder ein, Escape verlässt Isoliert und hebt dann die Hervorhebung auf, Fragezeichen listet alle Tasten. Pfeiltasten drehen die Figur, Umschalt und Pfeiltasten verschieben das Bild, Plus und Minus zoomen, gehalten weiter. 1 bis 6: vorn, hinten, linke Seite, rechte Seite, oben, unten. 0 setzt die Ansicht zurück, F passt die Figur ein, dann Hervorgehobenes, Umschalt Z führt zur Ansicht davor zurück. R setzt alles zurück, nur nicht Pose oder Clip. Die Menütaste öffnet das Menü des Hervorgehobenen. Tab verlässt die Figur.",
  ],
  viewFrom: ["View from {side}{height}", "Ansicht von {side}{height}"],
  viewFromAbove: ["View from above", "Ansicht von oben"],
  viewFromBelow: ["View from below", "Ansicht von unten"],
  sideFront: ["the front", "vorn"],
  sideFrontLeft: ["the front left", "vorn links"],
  sideLeft: ["the left", "links"],
  sideBackLeft: ["the back left", "hinten links"],
  sideBack: ["the back", "hinten"],
  sideBackRight: ["the back right", "hinten rechts"],
  sideRight: ["the right", "rechts"],
  sideFrontRight: ["the front right", "vorn rechts"],
  heightAbove: [", from above", ", von oben"],
  heightBelow: [", from below", ", von unten"],
  zoomedIn: ["Zoomed in", "Vergrößert"],
  zoomedOut: ["Zoomed out", "Verkleinert"],
  panned: ["View moved", "Ansicht verschoben"],
  viewWasReset: ["View reset", "Ansicht zurückgesetzt"],
  framedPart: ["Highlighted part fitted", "Hervorgehobenes eingepasst"],
  framedFigure: ["Figure fitted", "Figur eingepasst"],
  noViewBefore: ["No view before this one", "Keine Ansicht davor"],
  scene: ["Scene", "Szene"],
  floor: ["Floor", "Boden"],
  floorOff: ["Off", "Aus"],
  floorShadow: ["Shadow", "Schatten"],
  floorGrid: ["Grid", "Raster"],
  background: ["Background", "Hintergrund"],
  backgroundPlain: ["Plain", "Einfarbig"],
  backgroundHorizon: ["Studio", "Studio"],
  centre: ["Centre of mass", "Schwerpunkt"],
  centreOff: ["Off", "Aus"],
  centreOn: ["On", "An"],
  centreNote: [
    "Marks the body's centre of mass, with a plumb line from the floor to above the figure",
    "Markiert den Schwerpunkt des Körpers, mit einem Lot vom Boden bis über die Figur",
  ],
  isolateNote: ["The bones and what is highlighted, alone.", "Nur die Knochen und was hervorgehoben ist."],
  play: ["Play", "Abspielen"],
  pause: ["Pause", "Pause"],
  time: ["Time", "Zeit"],
  loop: ["Loop", "Schleife"],
  speed: ["Speed", "Tempo"],
  close: ["Close player", "Player schließen"],
  loading: ["Loading {name}", "{name} wird geladen"],
  cancelLoad: ["Stop loading", "Laden abbrechen"],
  seconds: ["s", "s"],

  // panel
  language: ["Language", "Sprache"],
  theme: ["Theme", "Farbschema"],
  themeLight: ["Light", "Hell"],
  themeDark: ["Dark", "Dunkel"],
  themeSystem: ["System", "System"],
  anatomy: ["Anatomy", "Anatomie"],
  poses: ["Stills", "Standbilder"],
  joints: ["Joints", "Gelenke"],
  moves: ["Clips", "Clips"],
  debug: ["Debug", "Debug"],
  view: ["View", "Ansicht"],
  lowerSheet: ["Make the list lower", "Liste verkleinern"],

  // anatomy
  search: ["Search muscles, bones, tendons", "Muskeln, Knochen, Sehnen suchen"],
  clearSearch: ["Clear search", "Suche leeren"],
  foundGroups: ["Groups", "Gruppen"],
  foundStructures: ["Single muscles, bones, tendons", "Einzelne Muskeln, Knochen, Sehnen"],
  noMatches: ["Nothing matches “{query}”.", "Nichts passt zu „{query}“."],
  highlighted: ["Highlighted", "Hervorgehoben"],
  clear: ["Clear", "Aufheben"],
  remove: ["Remove", "Entfernen"],
  liteListNote: [
    "The lighter model lists what it shows: its own surface and the deep muscles that show through it.",
    "Das leichtere Modell listet, was es zeigt: seine eigene Oberfläche und die tiefen Muskeln, die hindurchscheinen.",
  ],
  compareListNote: [
    "The comparison lists what either model shows.",
    "Der Vergleich listet, was eines der beiden Modelle zeigt.",
  ],
  pickHint: [
    "Nothing highlighted. Click the figure or a name in the list.",
    "Nichts hervorgehoben. Auf die Figur oder einen Namen in der Liste klicken.",
  ],

  // poses
  custom: ["Own pose", "Eigene Pose"],
  openFile: ["Open file", "Datei öffnen"],
  openFileHint: [
    "Opens a motion file (JSON): its poses and clips are listed under its name, above the library and the examples",
    "Öffnet eine Bewegungsdatei (JSON): Ihre Posen und Clips stehen unter ihrem Namen, über der Bibliothek und den Beispielen",
  ],
  saveFile: ["Save file", "Datei speichern"],
  saveFileHint: [
    "Saves the clip being made, else the own pose, into the open file or a new one, as a motion file (JSON)",
    "Speichert den Clip in Arbeit, sonst die eigene Pose, in die geöffnete Datei oder eine neue, als Bewegungsdatei (JSON)",
  ],
  closeFile: ["Close file", "Datei schließen"],
  examples: ["Examples", "Beispiele"],
  library: ["Library", "Bibliothek"],
  cannotShow: ["Cannot be shown: {reason}", "Lässt sich nicht zeigen: {reason}"],
  cannotPlace: ["{name} cannot be shown: {reason}", "{name} lässt sich nicht zeigen: {reason}"],
  newMove: ["New clip", "Neuer Clip"],
  newMoveHint: [
    "Starts a clip of your own: poses as keys at their times",
    "Beginnt einen eigenen Clip: Posen als Schlüsselposen zu ihren Zeiten",
  ],
  editMove: ["Edit clip", "Bearbeiten"],
  editMoveHint: [
    "Goes on with the clip shown and its keys; saving puts it into the file",
    "Arbeitet am gezeigten Clip und seinen Schlüsselposen weiter; Speichern legt ihn in die Datei",
  ],
  moveName: ["Name of the clip", "Name des Clips"],
  moveNameNote: ["Lowercase letters, digits and _", "Kleinbuchstaben, Ziffern und _"],
  endMove: ["Stop making this clip", "Diesen Clip nicht weiter bearbeiten"],
  endMoveNote: ["What is not saved is lost", "Ungespeichertes geht verloren"],
  keys: ["Keys", "Schlüsselposen"],
  noKeys: ["No keys yet.", "Noch keine Schlüsselposen."],
  keyTime: ["Time of the chosen key in seconds", "Zeit der gewählten Schlüsselpose in Sekunden"],
  passes: ["Passes", "Ohne Halt"],
  passesHint: [
    "The clip flows through this key without stopping; not at the first or last key",
    "Der Clip fließt ohne Halt durch diese Pose; nicht bei der ersten oder letzten",
  ],
  earlier: ["Earlier", "Früher"],
  earlierNote: ["Swap with the key before; the times stay", "Mit der Pose davor tauschen; die Zeiten bleiben"],
  later: ["Later", "Später"],
  laterNote: ["Swap with the key after; the times stay", "Mit der Pose danach tauschen; die Zeiten bleiben"],
  removeKey: ["Remove this key", "Diese Schlüsselpose entfernen"],
  putBack: ["Put back", "Einsetzen"],
  putBackHint: [
    "Puts the own pose, with what it is held on and its legs and arms that reach, into the chosen key",
    "Setzt die eigene Pose mit ihrem Halt und den Beinen und Armen, die zum Ziel reichen, in die gewählte Schlüsselpose ein",
  ],
  addKey: ["Add key", "Hinzufügen"],
  addKeyHint: [
    "Adds the own pose, or the pose shown, as a key at this time, with what it is held on",
    "Fügt die eigene oder die gezeigte Pose mit ihrem Halt als Schlüsselpose zu dieser Zeit hinzu",
  ],
  addAt: ["Time of the new key in seconds", "Zeit der neuen Schlüsselpose in Sekunden"],
  notATime: ["Not a time: type seconds, such as 1.5", "Keine Zeit: Sekunden eingeben, etwa 1,5"],
  timeTaken: ["Another key is at {time} s", "Bei {time} s liegt schon eine Schlüsselpose"],
  letsGo: ["Lets go", "Lässt los"],
  letsGoRow: ["{anchor}: lets go", "{anchor}: lässt los"],
  letsGoOn: [
    "{anchor}: held at this key; press to let go of it from this key's frame on",
    "{anchor}: bei dieser Schlüsselpose gehalten; drücken, um ab dem Bild dieser Schlüsselpose loszulassen",
  ],
  letsGoOff: [
    "{anchor}: let go from this key's frame on; press to keep holding it",
    "{anchor}: ab dem Bild dieser Schlüsselpose losgelassen; drücken, um weiter zu halten",
  ],
  letGoNothing: ["Nothing is held at this key.", "Diese Schlüsselpose hält nichts."],
  letGoUnknown: [
    "What this key holds shows once the clip can be played.",
    "Was diese Schlüsselpose hält, zeigt sich, sobald sich der Clip abspielen lässt.",
  ],
  letGoLast: [
    "The last key cannot let go: a later key has to follow.",
    "Die letzte Schlüsselpose kann nichts loslassen: Es muss eine spätere folgen.",
  ],
  letGoCannot: [
    "With {anchor} let go, the clip cannot be played: {reason}",
    "Wird {anchor} losgelassen, lässt sich der Clip nicht abspielen: {reason}",
  ],
  letGoNotHeld: ["{anchor} is not held at this key.", "{anchor} wird bei dieser Schlüsselpose nicht gehalten."],
  loops: ["Loops", "Wiederholt sich"],
  equipment: ["Equipment", "Geräte"],
  noEquipment: ["None", "Keine"],
  needKeys: ["Two keys or more make a clip that plays.", "Ab zwei Schlüsselposen lässt sich der Clip abspielen."],
  cannotPlay: ["Cannot be played: {reason}", "Lässt sich nicht abspielen: {reason}"],
  makeHint: [
    "Pose the figure in Joints, then add it here as a key. A key shows its pose: change it in Joints and put it back.",
    "Die Figur unter Gelenke in Pose bringen und hier als Schlüsselpose hinzufügen. Eine Schlüsselpose zeigt ihre Pose: unter Gelenke ändern und wieder einsetzen.",
  ],
  openFailed: ["Could not open {name}: {reason}", "{name} ließ sich nicht öffnen: {reason}"],
  hangNote: [
    "{poses}: limbs that hang (hang) are worked out by the pipeline; here they keep the angles written.",
    "{poses}: Hängende Gliedmaßen (hang) berechnet die Pipeline; hier behalten sie die geschriebenen Winkel.",
  ],

  // joints
  startFrom: ["Start from", "Ausgangspose"],
  startFromHint: [
    "Takes a pose over to edit by hand, with what holds it: the starting points first, then the poses of the open file, the library and the examples",
    "Übernimmt eine Pose zum Bearbeiten von Hand, mit ihrem Halt: zuerst die Ausgangslagen, dann die Posen der geöffneten Datei, der Bibliothek und die Beispiele",
  ],
  starts: ["Starting points", "Ausgangslagen"],
  startFrame: ["A frame of {name}", "Ein Bild aus {name}"],
  startNone: ["–", "–"],
  editHint: [
    "Drag a handle on the figure to move its joint. Select a joint to set its rotations.",
    "Einen Punkt an der Figur ziehen, um das Gelenk zu bewegen. Ein Gelenk auswählen, um seine Drehungen einzustellen.",
  ],
  holdsNote: [
    "The figure keeps its holds: when a joint moves, the whole figure moves with it, so that what holds stays where it holds.",
    "Die Figur behält ihren Halt: Bewegt sich ein Gelenk, bewegt sich die ganze Figur mit, sodass, was hält, dort bleibt, wo es hält.",
  ],
  letGo: ["Let go", "Loslassen"],
  letGoHint: [
    "Give up the holds and set the figure down on the floor",
    "Den Halt aufgeben und die Figur auf den Boden stellen",
  ],
  holdsGroup: ["Holds", "Halt"],
  right: ["Right", "Rechts"],
  left: ["Left", "Links"],
  notHeld: ["–", "–"],
  notHeldName: ["Not held", "Kein Halt"],
  pinned: ["Pinned", "Fixiert"],
  heldOn: ["{anchor}: held on", "{anchor}: gehalten an"],
  reachLegs: ["Leg bends to the foot", "Bein beugt sich zum Fuß"],
  reachOn: [
    "{leg}: bends to its held foot, so that heel and ball stay where they stand",
    "{leg}: beugt sich zum gehaltenen Fuß, sodass Ferse und Ballen stehen bleiben",
  ],
  reachOff: ["{leg}: hold its heel and ball first", "{leg}: zuerst Ferse und Ballen halten"],
  reachArms: ["Arm bends to the hand", "Arm beugt sich zur Hand"],
  reachArmOn: [
    "{arm}: bends to its held hand, so that the hand stays where it holds",
    "{arm}: beugt sich zur gehaltenen Hand, sodass die Hand bleibt, wo sie hält",
  ],
  reachArmOff: ["{arm}: hold one place of its hand first", "{arm}: zuerst eine Stelle der Hand halten"],
  holdsHint: [
    "On the floor or a prop a hold may slide along it; pinned, it stays where it is.",
    "Am Boden oder an einem Gerät darf ein Halt gleiten; fixiert bleibt er, wo er ist.",
  ],
  pivotNote: [
    "A ring stays in place: that joint only turns.",
    "Ein Ring bleibt an seinem Platz: Dieses Gelenk dreht sich nur.",
  ],
  noJoint: ["No joint selected.", "Kein Gelenk ausgewählt."],
  noJointHint: [
    "Click a handle on the figure or a name above.",
    "Einen Punkt an der Figur oder einen Namen oben anklicken.",
  ],
  deselect: ["Deselect", "Auswahl aufheben"],
  grip: ["Grip", "Faust"],
  wholeFigure: ["Whole figure", "Ganze Figur"],
  rotations: ["Rotations", "Drehungen"],
  position: ["Position", "Position"],
  posHeight: ["Height above the floor", "Höhe über dem Boden"],
  posSide: ["From the midline", "Von der Körpermitte"],
  posFront: ["From the pelvis", "Vom Becken"],
  cm: ["{n} cm", "{n} cm"],
  cmLeft: ["{n} cm left", "{n} cm links"],
  cmRight: ["{n} cm right", "{n} cm rechts"],
  cmForward: ["{n} cm forward", "{n} cm nach vorn"],
  cmBack: ["{n} cm back", "{n} cm nach hinten"],
  positionFixed: [
    "This joint only turns: moving its point would move the whole figure.",
    "Dieses Gelenk dreht sich nur: Wer seinen Punkt verschiebt, verschiebt die ganze Figur.",
  ],
  positionHeld: [
    "While the figure keeps its holds, move a joint by dragging it on the figure or by its rotations.",
    "Solange die Figur ihren Halt behält, ein Gelenk an der Figur ziehen oder über seine Drehungen bewegen.",
  ],
  resetValue: ["{name}: back to where the editing started", "{name}: zurück zum Stand vor der Bearbeitung"],
  outside: ["Farther than a body goes", "Weiter, als ein Körper kommt"],
  outsideMore: ["and {n} more", "und {n} weitere"],
  tooFar: ["{joint}, {rotation}: {by} too far", "{joint}, {rotation}: {by} zu weit"],
  tooFarSince: ["{joint}, {rotation}: {by} too far, {why}", "{joint}, {rotation}: {by} zu weit, {why}"],
  tooDeep: ["{part} and {other}: {by} too deep in each other", "{part} und {other}: {by} zu tief ineinander"],
  undo: ["Undo", "Rückgängig"],
  resetPose: ["Reset pose", "Pose zurücksetzen"],
  resetPoseHint: ["Back to the pose the editing started from", "Zurück zur Pose, von der die Bearbeitung ausging"],
  copyAngles: ["Copy angles", "Winkel kopieren"],
  copyAnglesHint: [
    "Copies the pose as an entry for rig/motion.yaml",
    "Kopiert die Pose als Eintrag für rig/motion.yaml",
  ],
  copied: ["Copied", "Kopiert"],
  copyFailed: [
    "Copying is blocked in this browser. Select the text and copy it by hand.",
    "Kopieren ist in diesem Browser gesperrt. Den Text markieren und von Hand kopieren.",
  ],

  // moves
  movesHint: [
    "The player stays in view in every tab, so muscles can be highlighted while a clip runs.",
    "Der Player bleibt in jedem Tab sichtbar. So lassen sich Muskeln hervorheben, während ein Clip läuft.",
  ],

  // debug
  debugIntro: [
    "What an agent gets to rebuild this view. It follows every change you make; copy it and paste it into the chat.",
    "Das bekommt ein Agent, um diese Ansicht nachzubauen. Es folgt jeder Änderung; kopieren und in den Chat einfügen.",
  ],
  copyState: ["Copy state", "Zustand kopieren"],
  stateModel: ["Model", "Modell"],
  stateMode: ["View mode", "Darstellung"],
  stateFigure: ["Figure", "Figur"],
  stateCamera: ["Camera", "Kamera"],
  stateCanvas: ["Canvas", "Bildfläche"],
  stateAngles: ["Edited angles", "Geänderte Winkel"],
  stateFile: ["Motion file", "Bewegungsdatei"],
  fileCounts: ["{poses} poses, {clips} clips", "{poses} Posen, {clips} Clips"],
  stateMaking: ["Clip being made", "Clip in Arbeit"],
  makingCounts: ["{keys} keys, key {key} chosen", "{keys} Schlüsselposen, Nr. {key} gewählt"],
  allShown: ["all shown", "alle sichtbar"],
  hiddenLayers: ["hidden: {list}", "ausgeblendet: {list}"],
  nothing: ["nothing", "nichts"],
  andMore: ["and {n} more", "und {n} weitere"],
  showsPose: ["Pose “{name}”", "Pose „{name}“"],
  showsClip: ["{name} at {time} s", "{name} bei {time} s"],
  noAngles: ["every angle at zero", "alle Winkel auf null"],
  perspective: ["Perspective", "Perspektive"],
  orthographic: ["Orthographic", "Orthografisch"],
  cameraAt: [
    "{type}, azimuth {azimuth}°, elevation {elevation}°, {distance} m away",
    "{type}, Azimut {azimuth}°, Elevation {elevation}°, {distance} m entfernt",
  ],
  marks: ["Marked points", "Markierte Punkte"],
  markPoints: ["Mark points on click", "Punkte per Klick markieren"],
  markHint: [
    "Clicks on the figure now mark a point instead of highlighting.",
    "Klicks auf die Figur markieren jetzt einen Punkt, statt hervorzuheben.",
  ],
  clearMarks: ["Clear marks", "Markierungen löschen"],
  noMarks: [
    "No points marked. Turn marking on and click the figure where the flaw is.",
    "Keine Punkte markiert. Markieren einschalten und die Figur an der fehlerhaften Stelle anklicken.",
  ],
  stateText: ["Text that is copied", "Text, der kopiert wird"],
  lines: ["{n} lines", "{n} Zeilen"],
  structures: ["{n} structures", "{n} Strukturen"],

  // the panel's keys, the help, the status region, the lists' filters (3.8-V8a)
  pageTitle: ["{name} viewer", "{name} – Betrachter"],
  panel: ["Panel", "Bedienfeld"],
  skipToPanel: ["Skip to the panel", "Zum Bedienfeld springen"],
  withKey: ["{label} ({key})", "{label} ({key})"],
  space: ["Space", "Leertaste"],
  spaceKey: ["Space on the figure", "Leertaste auf der Figur"],
  placing: ["Loading…", "Lädt …"],
  poseCount: ["{n} poses", "{n} Posen"],
  poseCountOne: ["1 pose", "1 Pose"],
  moveCount: ["{n} clips", "{n} Clips"],
  moveCountOne: ["1 clip", "1 Clip"],
  filterPoses: ["Filter poses", "Posen filtern"],
  filterMoves: ["Filter clips", "Clips filtern"],
  clearFilter: ["Clear filter", "Filter leeren"],
  keysHelp: ["Mouse and keys", "Maus und Tasten"],
  closeDialog: ["Close", "Schließen"],
  helpLists: ["In a list", "In einer Liste"],
  helpStage: ["On the figure", "Auf der Figur"],
  helpStageNote: [
    "These keys work from the start and after a click on the figure or on any button; Tab leads to the figure as well. In a list letters go to names, and only the digits still show the sides. While Joints is open, the keys that change the pose do nothing.",
    "Diese Tasten wirken von Anfang an und nach einem Klick auf die Figur oder einen Knopf; auch Tab führt zur Figur. In einer Liste führen Buchstaben zu Namen, nur die Ziffern zeigen weiter die Seiten. Solange Gelenke offen ist, tun die Tasten, die die Pose wechseln, nichts.",
  ],
  helpView: ["The view", "Die Ansicht"],
  helpEdit: ["Editing", "Bearbeiten"],
  helpPointer: ["With the mouse", "Mit der Maus"],
  pointerDrag: ["Drag", "Ziehen"],
  pointerRightDrag: ["Right-drag", "Rechts ziehen"],
  pointerWheel: ["Wheel", "Mausrad"],
  pointerRight: ["Right-click", "Rechtsklick"],
  doesTurn: ["Turn the figure", "Figur drehen"],
  doesMove: [
    "Move the picture; so do the middle button and Shift",
    "Bild verschieben; auch mit der mittleren Taste oder Umschalt",
  ],
  doesZoom: ["Zoom to the pointer; so does a drag with Ctrl", "Zum Zeiger zoomen; auch Ziehen mit Strg"],
  helpTrackpad: ["On a trackpad", "Auf dem Trackpad"],
  padShift: ["The same with Shift", "Dasselbe mit Umschalt"],
  padPinch: ["Pinch", "Auf- und Zuziehen"],
  doesTurnOrZoom: [
    "Turn the figure or zoom, as set in the View menu",
    "Figur drehen oder zoomen, wie im Menü Ansicht eingestellt",
  ],
  doesPan: ["Move the picture", "Bild verschieben"],
  doesPinch: ["Zoom to the pointer", "Zum Zeiger zoomen"],
  doesPick: ["Highlight a structure, or no longer", "Struktur hervorheben oder nicht mehr"],
  doesCome: ["Come close to it; beside the figure, show all of it", "Heranholen; neben der Figur alles zeigen"],
  doesAsk: ["Hide it, isolate it and more; in the list too", "Ausblenden, Isolieren und mehr; auch in der Liste"],
  helpTab: [
    "Tab and Shift+Tab always leave the figure and a list.",
    "Tab und Umschalt+Tab verlassen die Figur und jede Liste immer.",
  ],
  keyUpDown: [
    "Previous or next row; in Stills the pose shows",
    "Vorige oder nächste Zeile; unter Standbilder zeigt sich die Pose",
  ],
  keyLeftRight: [
    "Close or open a file or group; to the row above it or its first row",
    "Datei oder Gruppe schließen oder öffnen; zur Zeile darüber oder zur ersten darin",
  ],
  keyHomeEnd: ["First or last row", "Erste oder letzte Zeile"],
  keyPage: ["Ten rows up or down", "Zehn Zeilen nach oben oder unten"],
  keyEnter: [
    "Play or pause a clip, highlight, open or close",
    "Clip abspielen oder anhalten, hervorheben, öffnen oder schließen",
  ],
  keyLetters: [
    "The next name that starts with the letters typed",
    "Der nächste Name, der mit den getippten Buchstaben beginnt",
  ],
  keySlash: [
    "Search the list, from the figure too; Esc goes to the list",
    "Liste durchsuchen, auch von der Figur aus; Esc führt zur Liste",
  ],
  keyStep: ["Previous or next pose or clip of the list", "Eine Pose oder einen Clip der Liste zurück oder vor"],
  keyPlay: ["Play or pause the clip", "Clip abspielen oder anhalten"],
  keyFrame: ["One frame back or on", "Ein Bild zurück oder vor"],
  keyHide: [
    "Hide what is highlighted, else what is under the pointer",
    "Hervorgehobenes ausblenden, sonst was unter dem Zeiger liegt",
  ],
  keyIsolate: ["Isolate it; once more leaves Isolate", "Dasselbe isolieren; noch einmal verlässt Isoliert"],
  keyShowAll: ["Show all again, and leave Isolate", "Alles wieder einblenden und Isoliert verlassen"],
  keyBack: [
    "Back: close what is open, leave Isolate, clear the highlight",
    "Zurück: Offenes schließen, Isoliert verlassen, Hervorhebung aufheben",
  ],
  keyResetAll: ["Reset all but the pose or clip", "Alles zurücksetzen, nur nicht Pose oder Clip"],
  keyOtherSide: ["The pose or clip to the other side, or back", "Pose oder Clip zur anderen Seite oder zurück"],
  keyHelp: ["This list of keys", "Diese Liste der Tasten"],
  keyUndo: [
    "Undo hiding, isolating, clearing or resetting, or a change of the own pose or the clip being made",
    "Ausblenden, Isolieren, Aufheben oder Zurücksetzen rückgängig machen, oder eine Änderung der eigenen Pose oder des Clips in Arbeit",
  ],
  keyRedo: ["Redo", "Wiederholen"],
  keysHint: [
    "Drag turns the figure, the wheel or a pinch zooms, a double-click comes close, a right-click shows more.",
    "Ziehen dreht die Figur, Mausrad oder Auf- und Zuziehen zoomt, ein Doppelklick holt heran, ein Rechtsklick zeigt mehr.",
  ],
  keysHintMore: ["Mouse and keys", "Maus und Tasten"],
  touchHint: [
    "Drag to turn the figure, pinch to zoom. Tap a muscle for its name, hold it for more.",
    "Ziehen dreht die Figur, zwei Finger zoomen. Tippen nennt einen Muskel, Halten zeigt mehr.",
  ],
  closeHint: ["Close the hint", "Hinweis schließen"],
  creditShort: ["CC BY 4.0 · adapted from BodyParts3D, © DBCLS", "CC BY 4.0 · nach BodyParts3D, © DBCLS"],
  aboutCredit: ["Credit and licence", "Quelle und Lizenz"],
  about: ["About the model", "Über das Modell"],
  aboutSource: ["Source, documentation and downloads", "Quelltext, Dokumentation und Downloads"],
  aboutNotice: ["The notice that ships with the model", "Der Hinweis, der mit dem Modell kommt"],
  aboutSoftware: [
    "The viewer's build lists the software and the typeface it bundles, with their licences, in licenses.md.",
    "Der gebaute Betrachter führt die Software und die Schrift, die er mitbringt, mit ihren Lizenzen in licenses.md auf.",
  ],
  helpViewNote: [
    "Held, a key or a button of the View menu keeps moving.",
    "Gehalten bewegen eine Taste oder ein Knopf im Menü Ansicht weiter.",
  ],
  sayPose: ["Pose: {name}", "Pose: {name}"],
  sayClip: ["Clip: {name}", "Clip: {name}"],
  sayPlaying: ["Playing", "Läuft"],
  sayPaused: ["Paused", "Angehalten"],
  sayOtherSide: ["Other side on", "Andere Seite an"],
  sayOtherSideLeft: ["Other side off", "Andere Seite aus"],
  sayHighlight: ["{n} highlighted", "{n} hervorgehoben"],
  sayHighlightNone: ["Nothing highlighted", "Nichts hervorgehoben"],
  sayHidden: ["{n} hidden", "{n} ausgeblendet"],
  sayHiddenNone: ["Nothing hidden", "Nichts ausgeblendet"],
  sayAllReset: ["All reset", "Alles zurückgesetzt"],
  sayOpened: ["Opened {name}", "{name} geöffnet"],
  sayClosed: ["File closed", "Datei geschlossen"],
  saySaved: ["Saved {name}", "{name} gespeichert"],
  sayListEnd: ["End of the list", "Ende der Liste"],
  sayListStart: ["Start of the list", "Anfang der Liste"],
  sayUndone: ["Undone", "Rückgängig gemacht"],
  sayRedone: ["Redone", "Wiederhergestellt"],
  sayNoUndo: ["Nothing to undo", "Nichts rückgängig zu machen"],
  sayNoRedo: ["Nothing to redo", "Nichts zu wiederholen"],
} as const satisfies Texts;

export type Key = keyof typeof UI;

/** The text in the language; `{name}` in it is replaced by `values.name`. */
export function t(lang: Lang, key: Key, values?: Record<string, string | number>): string {
  const text: string = UI[key][lang === "en" ? 0 : 1];
  return values ? text.replace(/\{(\w+)\}/g, (whole, name: string) => String(values[name] ?? whole)) : text;
}

const LOCALE: Record<Lang, string> = { en: "en-GB", de: "de-DE" };

/** A share as a percentage in the language's number format, without the sign. */
export const percent = (lang: Lang, share: number) =>
  (share * 100).toLocaleString(LOCALE[lang], { maximumFractionDigits: 1 });

export const decimal = (lang: Lang, value: number) => value.toLocaleString(LOCALE[lang], { maximumFractionDigits: 1 });

const BODIES: Texts = {
  male: ["Male figure", "Männliche Figur"],
  female: ["Female figure", "Weibliche Figur"],
};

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
  chin_up_hang: ["Chin-up, hanging", "Klimmzug im Untergriff, hängend"],
  doorway_stretch: ["Doorway chest stretch", "Brustdehnung im Türrahmen"],
  plank: ["Plank", "Plank"],
  overhead_elbows_bent: ["Arms overhead, elbows bent", "Arme über Kopf, Ellenbogen gebeugt"],
  overhead_triceps_stretch: ["Overhead triceps stretch", "Trizepsdehnung über Kopf"],
  half_kneeling_stretch: ["Half-kneeling hip flexor stretch", "Hüftbeugerdehnung im Halbknien"],
  wall_sit: ["Wall sit", "Wandsitzen"],
  glute_bridge: ["Glute bridge", "Hüftheben"],
  squat_stand: ["Squat, standing", "Kniebeuge, Stand"],
  squat_bottom: ["Squat, bottom", "Kniebeuge, unten"],
  pike: ["Pike push-up, top", "Pike-Liegestütz, oben"],
  ring_hang: ["Hanging from the rings", "An den Ringen hängend"],
  ring_support: ["Support on the rings", "Stütz an den Ringen"],
  // of motion/
  front_lever: ["Front lever", "Front Lever"],
  back_lever: ["Back lever", "Back Lever"],
};

/** Poses to start an own pose from (`ui/joints.ts`), by how the figure stands, lies or hangs. */
const STARTS: Texts = {
  stand: ["Standing", "Stehend"],
  squat_stand: ["Standing, feet held", "Stehend, Füße gehalten"],
  supine_rest: ["Lying on the back", "Auf dem Rücken liegend"],
  plank: ["On hands and feet", "Auf Händen und Füßen"],
  half_kneeling_stretch: ["Kneeling on one knee", "Auf einem Knie"],
  chin_up_hang: ["Hanging from the bar", "An der Stange hängend"],
  wall_sit: ["Sitting against the wall", "An der Wand sitzend"],
};

const CLIPS: Texts = {
  crunch: ["Crunch", "Crunch"],
  side_bend: ["Side bend", "Seitneigung"],
  jumping_jack: ["Jumping jack", "Hampelmann"],
  chin_up: ["Chin-up", "Klimmzug im Untergriff"],
  push_up: ["Push-up", "Liegestütz"],
  handstand_push_up: ["Handstand push-up", "Handstand-Liegestütz"],
  squat: ["Squat", "Kniebeuge"],
  pike_push_up: ["Pike push-up", "Pike-Liegestütz"],
  // of motion/
  pull_up: ["Pull-up", "Klimmzug"],
  muscle_up: ["Muscle-up", "Muscle-up"],
  hanging_leg_raise: ["Hanging leg raise", "Beinheben im Hang"],
  skin_the_cat: ["Skin the cat", "Skin the Cat"],
  front_lever_pull_up: ["Front lever pull-up", "Klimmzug im Front Lever"],
  inverted_row: ["Inverted row", "Rudern unter der Stange"],
  dip: ["Dip on parallel bars", "Dip am Barren"],
  flag_lowering: ["Lowering into the flag", "Absenken in die Fahne"],
  kick_up: ["Kick-up to a handstand", "Aufschwung in den Handstand"],
  wall_walk: ["Wall walk", "Wall Walk"],
  wall_handstand_push_up: ["Handstand push-up at the wall", "Handstand-Liegestütz an der Wand"],
  box_pike_push_up: ["Pike push-up, feet on a box", "Pike-Liegestütz, Füße auf der Box"],
  cat_cow: ["Cat-cow", "Katze-Kuh"],
  standing_side_reach: ["Standing side reach", "Seitdehnung im Stand"],
  couch_stretch: ["Couch stretch", "Couch Stretch"],
  figure_four_stretch: ["Figure-four stretch on the back", "Figur-4-Dehnung im Liegen"],
  foam_roller_extension: ["Upper back over a foam roller", "Oberer Rücken über der Faszienrolle"],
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
  spine: ["Spine", "Wirbelsäule"],
  blade: ["Shoulder blade", "Schulterblatt"],
  collarbone: ["Collarbone", "Schlüsselbein"],
  fingers: ["Fingers", "Finger"],
  thumb: ["Thumb", "Daumen"],
};

/** The part whose name a joint goes by, where it is not the joint's own. */
const JOINT_PARTS: Record<string, string> = {
  shoulder: "collarbone",
  scapula: "blade",
  upper_arm: "shoulder",
  forearm: "elbow",
  radius: "elbow",
  hand: "wrist",
  thigh: "hip",
  shin: "knee",
  foot: "ankle",
};

/** The parts of the body that meet (`contact.shapes` of the metadata). */
const SHAPES: Texts = {
  pelvis: ["Pelvis", "Becken"],
  waist: ["Waist", "Taille"],
  lower_chest: ["Ribs", "Rippen"],
  chest: ["Chest", "Brustkorb"],
  breast: ["Chest", "Brust"],
  girdle: ["Collarbones", "Schlüsselbeine"],
  neck: ["Neck", "Hals"],
  head: ["Head", "Kopf"],
  upper_arm: ["Upper arm", "Oberarm"],
  forearm: ["Forearm", "Unterarm"],
  hand: ["Hand", "Hand"],
  fingers: ["Fingers", "Finger"],
  fingertips: ["Fingers", "Finger"],
  thigh: ["Thigh", "Oberschenkel"],
  shin: ["Lower leg", "Unterschenkel"],
  foot: ["Foot", "Fuß"],
};

/** Why a rotation goes no farther: the rules of the metadata (`jointRules`) by their names. */
const RULES: Texts = {
  hamstrings: ["the knee is straight", "das Knie ist gestreckt"],
  rectus_femoris: ["the hip is stretched back", "die Hüfte ist gestreckt"],
  hip_extension: ["the leg is not opened to the side", "das Bein ist nicht zur Seite geöffnet"],
  hip_abduction: ["the hip is not bent or turned out", "die Hüfte ist nicht gebeugt oder ausgedreht"],
  hip_adduction: ["with the hip bent like this", "bei dieser Beugung der Hüfte"],
  hip_rotation: ["with the hip bent like this", "bei dieser Beugung der Hüfte"],
  knee_rotation: ["the knee is not bent enough", "das Knie ist zu wenig gebeugt"],
  calf: ["the knee is straight", "das Knie ist gestreckt"],
  belly: ["the thigh meets the belly", "der Oberschenkel stößt an den Bauch"],
  arm_lift: ["in this direction", "in dieser Richtung"],
  arm_turn: ["with the arm raised like this", "bei dieser Hebung des Arms"],
  triceps: ["the arm is raised", "der Arm ist gehoben"],
  blade_up: ["the raised arm turns it already", "der gehobene Arm dreht es schon"],
  blade_shrug: ["the arm is raised", "der Arm ist gehoben"],
  shoulder_shrug: ["the shoulder is raised already", "die Schulter ist schon gehoben"],
  blade_forward: ["the arm is raised", "der Arm ist gehoben"],
  wrist: ["bent to the side as well", "zugleich zur Seite gebeugt"],
  fist: ["the hand is closed", "die Hand ist geschlossen"],
  fingers_back: ["the wrist is bent back", "das Handgelenk ist nach hinten gebeugt"],
  spine_turn: ["bent and turned at once", "zugleich geneigt und gedreht"],
  neck_turn: ["bent and turned at once", "zugleich geneigt und gedreht"],
};

const DOFS: Texts = {
  flexion: ["Flexion", "Beugung"],
  side_bend: ["Side bend", "Seitneigung"],
  rotation: ["Rotation", "Drehung"],
  abduction: ["Abduction", "Abspreizung"],
  horizontal: ["Horizontal swing", "Horizontalschwung"],
  protraction: ["Protraction", "Vorschub"],
  elevation: ["Elevation", "Hebung"],
  upward: ["Upward rotation", "Aufwärtsdrehung"],
  supination: ["Supination", "Supination"],
  deviation: ["Deviation", "Seitabweichung"],
  dorsiflexion: ["Dorsiflexion", "Dorsalextension"],
  inversion: ["Inversion", "Inversion"],
  extension: ["Extension", "Streckung"],
  lift: ["Raising the arm", "Heben des Arms"], // the arm's own angles, which the rules take
  turn: ["Turning the arm", "Drehen des Arms"],
};

const SIDES: Texts = { r: ["right", "rechts"], l: ["left", "links"] };

const ANCHORS: Texts = {
  body: ["Whole body", "Ganzer Körper"],
  palm: ["Palm, gripping", "Hand, greifend"],
  flat_palm: ["Palm, flat", "Hand, flach"],
  palm_heel: ["Heel of the palm, on top of a bar", "Handballen, auf der Stange"],
  false_grip: ["False grip", "Falscher Griff"],
  ball: ["Ball of the foot", "Fußballen"],
  knee: ["Knee", "Knie"],
  heel: ["Heel", "Ferse"],
  toes: ["Toes", "Zehen"],
  upper_back: ["Upper back", "Oberer Rücken"],
  back: ["Back", "Rücken"],
  buttock: ["Buttock", "Gesäß"],
  seat: ["Sit bones", "Sitzbeinhöcker"],
  forearm: ["Forearm", "Unterarm"],
  foot_edge: ["Outer edge of the foot", "Fußaußenkante"],
  shin: ["Front of the shin", "Schienbein"],
  instep: ["Instep", "Spann"],
  ankle: ["Outer ankle", "Außenknöchel"],
  forehead: ["Forehead", "Stirn"],
  hand_back: ["Back of the hand", "Handrücken"],
  fist: ["Fist, knuckles", "Faust, Knöchel"],
  finger_pads: ["Finger pads", "Fingerkuppen"],
  fingertip: ["Fingertip", "Fingerspitze"],
  head_side: ["Side of the head", "Seite des Kopfes"],
  hips_front: ["Front of the hips", "Hüfte vorn"],
  crown: ["Crown of the head", "Scheitel"],
  upper_arm_back: ["Back of the upper arm", "Oberarm hinten"],
};

/** `side_bend_left` → `Side bend left`, for names no table knows yet. */
export const fallback = (id: string) => id.charAt(0).toUpperCase() + id.slice(1).replaceAll("_", " ");

const from = (table: Texts) => (lang: Lang, id: string) => table[id]?.[lang === "en" ? 0 : 1] ?? fallback(id);

/** What joins a figure after its first picture (`Later`, state/figure.svelte.ts). */
const LATER: Texts = {
  lite: ["Lighter model", "Leichteres Modell"],
  face: ["Face", "Gesicht"],
  library: UI.library,
};

export const figureName = from(BODIES);
export const laterName = from(LATER);
export const layerName = from(LAYERS);
export const regionName = from(REGIONS);
/** A pose by its key (`library/<file>/<name>`, debug.ts): by its name, wherever it comes from. */
export const poseName = (lang: Lang, key: string) => from(POSES)(lang, nameOf(key));
/** A pose as a starting point of an own pose, else by its name. */
export const startName = (lang: Lang, key: string) => (STARTS[key] ? from(STARTS)(lang, key) : poseName(lang, key));
export const clipName = (lang: Lang, key: string) => from(CLIPS)(lang, nameOf(key));
export const dofName = from(DOFS);
/** A place on the body that holds (`anchors` of the metadata), by its name without the side. */
export const anchorName = from(ANCHORS);
/** An anchor by its own name (`ball_r`) in words: its place, then its side where it has one. */
export function anchorLabel(lang: Lang, anchor: string): string {
  const pair = anchor.match(/^(.*)_([rl])$/);
  return pair ? `${anchorName(lang, pair[1])} (${from(SIDES)(lang, pair[2])})` : anchorName(lang, anchor);
}

export function partName(lang: Lang, part: string, side?: string) {
  const name = from(PARTS)(lang, part);
  return side ? `${name} (${from(SIDES)(lang, side)})` : name;
}

/** A name with its side, `upper_arm_r`, as the words of a table, by `key` of the name without it. */
function sided(texts: Texts, lang: Lang, name: string, key = (base: string) => base): string {
  const [, base, side] = name.match(/^(.*?)(?:_([rl]))?$/)!;
  const word = from(texts)(lang, key(base));
  return side ? `${word} (${from(SIDES)(lang, side)})` : word;
}

/** The part a joint belongs to: `spine_03` to the spine, `index_02` to the fingers. */
const partOf = (joint: string) =>
  JOINT_PARTS[joint] ??
  joint.replace(/^(spine|neck|thumb)_\d+$/, "$1").replace(/^(index|middle|ring|little)_\d+$/, "fingers");

/** What a pose lies outside of, in words: a joint, its rotation and why it goes no farther, or two parts that meet. */
export function breachText(lang: Lang, { rule, of, by }: Breach): string {
  if (rule === "contact") {
    const [other, part] = of.map((name) => sided(SHAPES, lang, name));
    return t(lang, "tooDeep", { part, other, by: `${Math.round(by * 1000)} mm` });
  }
  const dofs = of.map((key) => key.slice(key.lastIndexOf(".") + 1)).filter((dof) => dof in DOFS);
  const values = {
    joint: sided(PARTS, lang, of[0].slice(0, of[0].lastIndexOf(".")), partOf),
    rotation: dofs.map((dof) => dofName(lang, dof)).join(" + "),
    by: `${Math.max(1, Math.round(by))}°`,
  };
  return rule in RULES
    ? t(lang, "tooFarSince", { ...values, why: from(RULES)(lang, rule) })
    : t(lang, "tooFar", values);
}

/** Every table, for the completeness test. */
export const TABLES = { UI, BODIES, LAYERS, REGIONS, POSES, STARTS, CLIPS, PARTS, SHAPES, RULES, DOFS, SIDES, ANCHORS };
