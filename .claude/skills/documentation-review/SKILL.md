<!-- gbg:managed begin v2.9.0 — rewritten by `gbg sync`; do not edit -->
# /documentation-review

Documentation is true to the code, correct, consistent and self-contained; the change guard, the checks and a verifier agent check each fix.

Run it when the owner asks for it, and not otherwise: nothing else starts a run. It ends when
nothing is open after its last pass, or the owner ended it.

**Run it to its end in one sitting.** Every step below is one command, and the run is not finished
until `gbg run close` has written its report. A run left open blocks the next one, and a session
that stopped in the middle has spent its agents for nothing.

## The steps

1. `gbg run documentation-review` — opens the run and writes the first stage's arguments. Add `--readers open` or
   `--readers both` for the open readers, `--model <name>` to name the careful model, `--sequential`
   to launch one agent at a time. It refuses a tree with uncommitted changes to tracked files.
2. Launch the agents with the `Workflow` call the verb just printed: the driver at the path it names,
   copied into the run's own scratch with the stage's arguments spliced in, so the call passes no
   args. Never the pinned package's own `drivers/run.js`, which `Workflow` refuses because it lies
   outside the working directory. Julia cannot launch an agent and only this session can, which is
   why the verb stopped here.
3. Save what the `Workflow` RETURNED — the whole object — as `returned.json` in the stage's own
   directory, which the verb named: the collect falls back on it for an agent whose result file never
   appeared. Then `gbg run collect`, which reads what the agents wrote. Exit 2 means a role wrote
   nothing, or the tree moved under them; the first is relaunched once, the second is the owner's to
   answer.
4. `gbg run cost <dir>` — records what the stage's agents cost, from the transcripts under the
   directory the `Workflow` result names (the one holding its `journal.jsonl`). The launch's own
   token figure counts a tenth of the real cost; the transcripts are the source. Then
   `gbg run next`, which moves to the next stage and says what it wants. Repeat 2 to 4 until it says
   the run is ready to close.
5. At a FIX stage it writes the open findings instead of launching agents. Fix each in the
   documentation and commit it with `gbg docfix commit --message "…" --finding <id>` — a change that
   fixes several findings names them all, `--finding <id>,<id>` — which asks the
   change guard first and refuses a change that breaks a rule the run opened clean on; it also names
   every cross-reference it cannot resolve, as a warning. Never edit code or the config here, and
   never change a formula — what the page renders as mathematics;
   turning a code span into a math span with the same text, or back, is the one respelling allowed.
   A finding whose fix needs any of those is PARKED for the owner with
   `gbg run park <id> --why "<what it would change>"`: a question about it stands, and no pass works
   on it until he answers; park also a finding you believe is no defect, and say why, since his
   answers include "not a defect". A finding a fix already committed turned out to fix too is
   recorded with `gbg run covered <id> --by <the finding that commit names>`; one fixed by a commit
   made with git alone, outside `gbg docfix commit`, with `gbg run covered <id> --by-commit <sha>`,
   which has the guard read that commit first and refuses it on any code. One whose text was right
   before the pass began — carried from an earlier run and fixed since — is recorded with
   `gbg run covered <id> --already`, and its verifier judges the text as it stands. A finding with a
   fix committed is never parked: its verifier judges the fix. EVERY finding of the
   pass is committed, covered or parked before `gbg run next`, which refuses otherwise and names
   those left — a run has one fix pass, so a finding left untouched is never worked on. One the
   owner answered "fix it on my ruling" and you could not fix goes on, named, to be judged. `gbg run next` then builds the site, and a red build
   names the pass's commits that touched the files it complains about: fix those with further
   docfix commits. One verifier per place then judges the pass's fixes with the diff; a pass that
   committed nothing closes the run instead. A verify stage none of whose verifiers has written —
   launched by mistake, or reached before this refusal existed — goes back to its fix stage with
   `gbg run back`.
6. `gbg run close` — writes the record and the report, and puts what is still open on the owner's
   work queue. COMMIT `.gbg/runs/<id>/` yourself, and `.gbg/questions.json` if it changed:
   `gbg docfix commit` leaves both out on purpose, and nothing else commits them. A fix may grow a unit of prose by a small allowance — ten words, or five
   percent — and the close re-records what grew in the prose-shape baseline: commit that file with
   the record. More than the allowance is refused inside a run, as a code change would be. A run ENDED EARLY with `gbg run abandon` keeps its
   record only if an agent RAN, and is committed the same way; one that launched nothing is deleted by the
   verb, id and all, and any findings it was carrying go back to the run that found them.
## What it may not do

- It never starts another run, never raises the budget, and never edits the instrument.
- It never fixes what it was not asked to fix: this instrument's findings are documentation's, and a code defect becomes a question.
- `gbg run abandon` ends a run the owner does not want continued. Its findings are dropped.

<!-- gbg:managed end -->
