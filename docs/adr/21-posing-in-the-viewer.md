# 21. Posing in the viewer

The interface is [viewer-pose-editing.md](viewer-pose-editing.md); the rules behind it:

- **Open** one motion file, public JSON only (YAML would need a parser), on top of the examples as shipped, spelled out by the ports' rules ([ADR 18](18-reference-data-for-ports.md)), placed by `Holds.pose`, played by `playClip`. **`base`** builds on the examples as written, in both runtimes. **Save** downloads the file (a page cannot write back), every joint to 0.01°, with `setup`, `hold` and `reach`.
- **Holds** per anchor; **limbs that reach** are pinned where they stand when set (`Holds.pinned`), and each change places the root, then bends them (`Holds.keep`). A pin on a pose by itself holds nothing ([ADR 15](15-poses-and-clips-as-data.md)).
- **Keys by origin** (owner): an example by its name, `file/<name>`, `library/<file>/<name>`, `making/<name>` ([viewer-tabs.md](viewer-tabs.md)); a bare name in a state copied from an older viewer still reads.
- **Keys on the stage** act only while it has focus (WCAG 2.1.4); lists are APG trees with the pose following focus, safe because a library pose is placed only after 150 ms of rest; zoom 0.25–12 m; a held key moves at its own rate; nothing glides. Interface changes leave the verification shots pixel-identical.
- **The debug state** carries holds, reach, the open file and the clip being made. A clip is set once and held at its end (`LoopOnce`).
