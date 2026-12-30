# Sharing a BinML checkout

Use one integration checkout for `main` and one Git worktree per assignment. The pull request records who owns a change. A private handoff tells the next reviewer which revision to test and what remains unresolved.

## Find the current owner

From the integration checkout, fetch the current state and inspect the open pull requests.

```sh
git fetch origin
git fetch origin refs/heads/main:refs/remotes/origin/main
git rev-parse origin/main
gh pr list --state open
git worktree list
gh run list --branch main --event push --commit "$(git rev-parse origin/main)"
```

The explicit refspec refreshes main even when the checkout fetches only its feature branch.
Compare the result with `git ls-remote origin refs/heads/main`.
Confirm that the tests succeeded on that exact revision. Inspect each relevant PR's description and file list. If another person or agent owns the same paths, agree on the scope before editing. Resume an existing assignment in its original worktree. Leave the integration checkout and other contributors' trees untouched during development.

## Start a separate task

For example, a maintainer working on replay tests could use the following layout. Choose a new owner and topic for each task. Use an absolute worktree path so that a link to the integration checkout cannot redirect the new directory.

```sh
branch=codex/replay-tests
tree="$HOME/Developer/BinML-wt/codex-replay-tests"
git worktree add "$tree" -b "$branch" origin/main
cd "$tree"
export BINML_BROKER_DB="$tree/.test-broker.db"
export BINML_LSST_DB="$tree/.test-lsst.db"
```

Use a fresh Python environment with an editable install of this worktree.
Follow the [development setup](../CONTRIBUTING.md#development-setup) after the clone step.
An older editable install can redirect test subprocesses to another checkout.
Verify the import with `python -c "import binml; print(binml.__file__)"`.

Keep shared models and research inputs read-only. Use isolated test databases and a separate local port. Never run a second ingestion worker against live data.

Claim the task before development. Run the required checks below on the starting tree, push the branch and open a draft PR with a short description of the intended change and paths. If the branch is identical to main, an empty claim commit can establish a PR diff. Keep such commits out of main by squashing the completed PR.

## Make the verification repeatable

Add a regression for changed behaviour. Stage files by path and inspect the staged diff. Before every push run the Python suite, plus the dashboard suite for web changes.

```sh
python -m pytest tests/ -q
node --test tests/test_rubin_cutouts.cjs
git status --short
git rev-parse HEAD
```

Before integration, fetch the current main and rebase your work on it. Repeat the checks if the base or change has moved. Never force-push a published branch. If updating it would rewrite shared history, coordinate a fresh branch with the maintainer. Reserve version and release edits for the final [release commit](releasing.md).

For scientific results or user-facing metrics, the reviewer should rerun the comparison on the claimed inputs and record any disagreement. Identify saved predictions, simulations and independently labelled data separately. Preserve frozen models, manuscript files and previous result artifacts. Obtain explicit owner approval for live changes and paid runs.

## Hand over the tested revision

Keep the current summary outside Git, for example in `~/Developer/BinML/HANDOFF.md`. Put separate dated replies and logs alongside it. Share only a concise, non-sensitive summary on the PR. Exclude private paths, data, host details and credentials.

| Record | What the next reviewer needs |
| --- | --- |
| Scope | PR, branch, exact head and base revisions, owner and affected paths |
| Evidence | Reproduction command, expected and observed results, skipped checks and limits |
| Decision | What can merge, what is blocked and which decision needs the owner |
| Running work | Command, PID, log location and stop condition for each active job |
| Next step | One named reviewer and the specific check to repeat |

Check the PR head again before merging. A review applies to the tested revision. Squash the approved PR, fetch main, verify the merged diff and wait for its checks. Fast-forward a clean integration checkout. Record deployment and live verification separately when authorized. Only the worktree owner should remove their merged worktree and branch, after checking that all local and ignored files are accounted for.
