import type { BodyId } from "../bodies";
import type { Lang, Mode } from "../engine/meta";
import { clipName, figureName, poseName, t } from "../i18n";

// What the status region says (ui/Status.svelte): the changes of the viewer's state that a screen reader would not
// hear otherwise, in words.

/** The part of the viewer's state the status region follows. */
export interface Seen {
  body: BodyId;
  coming: BodyId | null; // the body chosen, while it loads
  pose: string | null;
  clip: string | null;
  playing: boolean;
  otherSide: boolean;
  loading: string | null; // the clip whose frames are being placed
  failed: { poses: Record<string, string>; clips: Record<string, string> }; // why one cannot be shown, by key
  highlight: number; // structures highlighted
  hidden: number; // structures taken away
  mode: Mode;
  resets: number; // how often all was reset
  file: string | null; // the motion file open
}

/** A message by what it is about: a later one of the same kind takes the place of one not yet said. */
type News = [
  kind: "body" | "shown" | "play" | "side" | "load" | "fail" | "highlight" | "hidden" | "mode" | "reset" | "file",
  text: string,
];

/** What changed from `was` to `now`, in words. */
export function news(lang: Lang, was: Seen, now: Seen): News[] {
  if (now.resets !== was.resets) return [["reset", t(lang, "sayAllReset")]]; // which says the rest
  const out: News[] = [];
  if (now.body !== was.body) {
    out.push(["body", figureName(lang, now.body)]);
    was = { ...was, file: now.file, failed: now.failed }; // each body's own: nothing was opened, closed or refused
  }
  if (now.clip && now.clip !== was.clip) {
    const name = t(lang, "sayClip", { name: clipName(lang, now.clip) });
    out.push(["shown", now.playing ? `${name}. ${t(lang, "sayPlaying")}` : name]);
  } else if (now.pose && now.pose !== was.pose) {
    out.push(["shown", t(lang, "sayPose", { name: poseName(lang, now.pose) })]);
  } else if (now.clip && now.playing !== was.playing) {
    out.push(["play", t(lang, now.playing ? "sayPlaying" : "sayPaused")]);
  }
  if (now.otherSide !== was.otherSide) {
    out.push(["side", t(lang, now.otherSide ? "sayOtherSide" : "sayOtherSideLeft")]);
  }
  if (now.coming && now.coming !== was.coming) {
    out.push(["load", t(lang, "loading", { name: figureName(lang, now.coming) })]);
  } else if (now.loading && now.loading !== was.loading) {
    out.push(["load", t(lang, "loading", { name: clipName(lang, now.loading) })]);
  }
  for (const kind of ["poses", "clips"] as const) {
    for (const [key, reason] of Object.entries(now.failed[kind])) {
      if (key in was.failed[kind]) continue;
      const name = kind === "poses" ? poseName(lang, key) : clipName(lang, key);
      out.push(["fail", t(lang, "cannotPlace", { name, reason })]);
    }
  }
  if (now.highlight !== was.highlight) {
    out.push([
      "highlight",
      now.highlight ? t(lang, "sayHighlight", { n: now.highlight }) : t(lang, "sayHighlightNone"),
    ]);
  }
  if (now.hidden !== was.hidden) {
    out.push(["hidden", now.hidden ? t(lang, "sayHidden", { n: now.hidden }) : t(lang, "sayHiddenNone")]);
  }
  if (now.mode !== was.mode) out.push(["mode", `${t(lang, "viewMode")}: ${t(lang, now.mode)}`]);
  if (now.file !== was.file) {
    out.push(["file", now.file ? t(lang, "sayOpened", { name: now.file }) : t(lang, "sayClosed")]);
  }
  return out;
}
