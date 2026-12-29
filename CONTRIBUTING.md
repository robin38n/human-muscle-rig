# Contributing

[README.md](README.md#run-it) explains how to build and check the model. If you are looking for something to work on, have a look at the [open issues](https://github.com/robin38n/human-muscle-rig/issues).

Please start the title of your pull request with the kind of change, such as `fix: ...` or `feat: ...`. The changelog is written from these titles. In the description, tell us what you changed and why. If the change shows on the figure, a picture from before and one from after make it much easier to review. Take both in the same pose and from the same angle. If you measured something, include the numbers.

If your change breaks something else, please fix that in the same pull request, and ask there if you get stuck. You may also come across a problem that was there before. Fix it if you like, or open an issue so that it doesn't get lost. You won't find a list of known problems in this repository, because we either fix a problem or open an issue for it.

## Using the work of others

Apps ship this model, so everything in it has to be free for them to use. If you add something that is not your own, such as code, a mesh, a motion, a picture, a typeface or data, read its licence where it was published. Then tell us in the pull request where it comes from and which licence it has.

| What you want to use | May it come in? |
|---|---|
| a work in the public domain, or under CC0 or the Unlicense | Yes. Name it in [docs/sources.md](docs/sources.md). |
| a work under CC BY, MIT, BSD, ISC or Apache 2.0, or a typeface under the OFL | Yes. Give the credit that its licence asks for in [NOTICE.md](NOTICE.md). |
| a work under a ShareAlike, NonCommercial or NoDerivatives licence, the GPL or the like | No. Its terms would apply to every app that uses the model. |
| a work without a licence, or one whose licence you can't find | No. Only its author may pass it on, but you can ask them. |
| a measured value, a fact, a method or a formula from a paper | Yes, these are free for everyone. Take them from a paper under an open licence if there is one, name it in [docs/sources.md](docs/sources.md), and leave its text, figures and tables there. |

Every licence in the second row except CC BY also wants its text passed on with the work. Add that text to `NOTICE.md` under a heading with the name of the licence, because `NOTICE.md` goes out with every release. Code that needs a credit keeps it in its own file too, in two comments at the top: `SPDX-FileCopyrightText: 2019 Jane Doe` and `SPDX-License-Identifier: MIT`.

All of this also counts for what an AI writes for you: if it repeats somebody's code or text, the licence of that work applies. A tool that only builds or checks the model, such as Blender, is not part of it and may have another licence.

## What to document

Most changes need no extra text. A clear name, a test or a configuration file is better than a document, because nobody notices when a document goes out of date.

For the same reason the code has no comments and no docstrings, in any language. If somebody could go wrong without one, let the code say it: with a name, an assertion, a test or a key in the configuration. Write the reason for your change in the commit message. A test refuses comments, except the credit of others' code and marks for tools such as `# noqa: E731`.

Some changes do affect a document:

| Your change | What to update |
|---|---|
| changes something that app developers rely on, such as a file name, a joint or a field in the metadata | the [integration guide](docs/INTEGRATION.md) |
| makes a decision that later changes have to follow | a new file in [docs/adr](docs/adr/README.md), if it meets the conditions below |
| makes the figure look clearly different | a page in [docs/progress](docs/progress/README.md), if it meets the condition below; this can wait until the next release |

`CHANGELOG.md` and `VERSION` only have to be up to date when a release is made. You can put all of this into one pull request or split it up, whichever suits you.

## When a decision needs a record

The records in `docs/adr` keep the decisions that shape this project, the reasons for them and the ideas that were rejected. Write a new one only if all three of these are true:

1. Someone could undo the decision by accident, without knowing why it was made.
2. It is hard to reverse, it changes what apps receive, or it rules out an idea that people are likely to suggest again.
3. Code, configuration and tests cannot express it. If a test can check it, write the test instead.

For example, "the model never uses sources under a ShareAlike licence" needs a record. A tuned number, the limit of a check, a repaired fold in the surface or the position of a button does not.

Once a record is merged, its text stays as it is. If your change goes against a record, say so in the pull request and add a new record that replaces the old one. The [overview of the records](docs/adr/README.md) shows the format.

## When a change gets a page with pictures

The pages in `docs/progress` show how the figure has changed from release to release. A change belongs there if someone who knows the last release would notice it on the whole figure, as it appears when the viewer opens, without being told where to look. A new part of the figure, such as the face, belongs there too. If the difference only shows up close or in one pose, the picture in your pull request is enough.
