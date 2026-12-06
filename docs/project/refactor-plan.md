# Refactoring the existing code

The refactor happens **in place**: move a file into the package with `git mv`, then change it. There
is no frozen copy. Git history is the reference: `git show 490027e:<path>` shows any file as it was
before the refactor started.

The existing scripts are reliable for *intent*: the architecture, the plots, the shape of the
pipeline. They are not reliable for *behaviour*. Several are wrong in ways that invalidate the
published numbers (`discovery-report.md`).

- Phases, dependencies, risks and acceptance criteria: `implementation-plan.md`
- Defects, required behaviour and acceptance tests: `known-defects.md`
- Which existing file becomes which module: `file-map.md`

## Rules

1. **Check before keeping.** Before a function survives into `src/hft/`, check it against
   `known-defects.md`.
2. **Do not try to reproduce the old metrics.** They were produced with look-ahead normalisation,
   invalid labels and shuffled predictions. A different score after the fix is expected.
3. **One phase per branch and per plan.** Start each phase with `/plan`. End it with the definition
   of done in `implementation-plan.md` §4.12.
4. **Tests first.** Each defect has an acceptance test described in `known-defects.md`. Write it, see
   it fail, then change the code.
5. **Literals become config, values unchanged.** When a hard-coded value moves to `configs/`, keep the
   value that the code actually used and say so in the commit. Changing a value is a separate,
   explicit step that the user decides.
6. **Delete dead code** instead of carrying it along: duplicates and stray output folders. Git keeps
   it. The one exception, by the user's decision, is `legacy/` (formerly `obsolete/`). It is kept as
   reference and never imported.
7. **Scope discipline.** A newly found defect is added to `known-defects.md` as `open` and reported.
   It is not fixed inside an unrelated phase.
8. **The user runs long or credentialed jobs.** Anything that needs credentials or takes hours (the
   full `hft ingest` run, training) is run by the user. Prepare the command and the expected output; do not start it unasked.
