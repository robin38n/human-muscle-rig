## Checklist

- [ ] One topic, and the title is a conventional commit (`fix: ...`, `feat: ...`)
- [ ] Pipeline or rig changed: `uv run python -m pipeline all --blender --body both` passes. Without a Mac or the time for it, leave it open: the check "Model" below builds both bodies with your change, and its summary says what fails, what got worse or better, with pictures before and after
- [ ] Viewer or tools changed: `pnpm check && pnpm test` passes
- [ ] No check limit moved, or the reason is below
- [ ] The model looks different: a page in [docs/progress](https://github.com/robin38n/human-muscle-rig/blob/main/docs/progress/README.md)

## What changes

<!-- One or two sentences, what it costs or leaves open, and the issue: Closes #... -->

## Before and after

<!-- If one can see it: a picture of each, same pose and camera. -->

## Made with

- [ ] AI, which model: <!-- e.g. Claude Opus 5.6 -->
- [ ] By hand
