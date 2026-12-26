---
name: project-issues
description: >-
  Use for project management through GitHub Issues, in software and research repositories: capturing future work as an issue, resuming work ("where were we?"), picking up an issue, reviewing and merging pull requests, pausing work, and converting TODO comments. Trigger when the user says something should be done later or in the future ("we should ...", "later I want ...", "add a TODO", "note that ...", "make an issue"), asks "where were we", "what's open", "what should I work on", "pick up #12", "process the review on PR #15", "let's stop here", or asks to turn TODO/FIXME comments into issues.
---

# Project management with GitHub Issues

All future work lives in GitHub Issues on the repository's `origin` remote. Do not keep TODO lists in files. Use the `gh` CLI for everything.

The user reviews every issue before it is stored. **Never create, edit, label or close an issue without explicit approval of the exact content**, except for the bookkeeping actions in sections 3 and 4 that the user has started by picking an issue or asking to process a review.

## 0. Project settings

This skill is generic. Everything specific to one repository lives in `AGENTS.md` at the repository root. **Read it before anything else.** Where it differs from this skill, `AGENTS.md` wins.

`AGENTS.md` should contain these sections (all optional):

| Section | Contents |
|---|---|
| Extra type labels | Type labels beyond the base set, e.g. `experiment`, `paper`, `data` in a research repo |
| Coding skills | The skills that define code quality in this project |
| Quality checks | The exact commands for lint, type checks, tests, docs build |
| Environment | Interpreter versions, environment variables, platform pitfalls |
| Releases | How versions are planned and published, e.g. package releases, or a tagged version for a paper submission archived on Zenodo for a DOI |

If `AGENTS.md` is missing or lacks a section this skill needs, look at the project's config (`pyproject.toml`, `.pre-commit-config.yaml`, `Makefile`, `package.json`, CI workflows) and propose the missing section to the user. Write it to `AGENTS.md` after approval, so the next session does not have to rediscover it.

The default branch is the one `gh repo view --json defaultBranchRef` reports; below it is called `main`.

## Labels and milestones

Every issue gets exactly one type label and one size label, and optionally a priority label and a milestone.

| Group | Labels | Meaning |
|---|---|---|
| Type | `bug`, `enhancement`, `documentation`, `refactor`, plus extra types from `AGENTS.md` | What kind of work |
| Priority | `priority:high`, `priority:low` | No label means normal priority |
| Size | `size:small`, `size:medium`, `size:large` | Small: under an hour. Medium: one work session. Large: several sessions, consider splitting |
| Status | `in-progress` | Being worked on now |

Milestones group issues by deadline (a release, a paper submission). Suggest one only if an open milestone fits; propose a new milestone only when the user mentions a deadline.

On first use in a repository, compare `gh label list` with the table and `AGENTS.md`. Propose creating all missing labels in one go and create them after approval:
```bash
gh label create "<name>" --color "<hex>" --description "<meaning>"
```

## 1. Capturing future work

Trigger: the user describes something to be done in the future.

1. **Clarify only if needed.** If the goal or the "done" condition is unclear, ask one short question. Otherwise draft directly.
2. **Search for related issues** (open and closed):
   ```bash
   gh issue list --state all --search "<keywords>" --limit 20
   ```
   Also look at the files the request touches, so the draft can name them.
   - Possible duplicate: say so and ask whether to update that issue instead.
   - Related work: add it under Related as `related to`, `blocked by`, `blocks`, or `part of`. Issues in other repositories are written `owner/repo#N`.
3. **Draft in the chat**, in this format, and ask for approval:

   ````markdown
   **Title:** <imperative, specific, under ~70 characters>
   **Labels:** <type>, <size>[, <priority>]
   **Milestone:** <name or none>

   ```markdown
   ## Goal
   <1-3 sentences: what and why>

   ## Done when
   - [ ] <verifiable outcome>
   - [ ] <verifiable outcome>

   ## Related
   - <#N relation, or file paths; omit the section if empty>
   ```
   ````

   Keep it clear and to the point. No filler, no restating the title, no implementation essays. Outcomes in "Done when" must be checkable: a test exists, a doc page mentions X, a figure is produced, a table is regenerated.
4. **Revise** until the user approves. Several issues from one request: draft them all, numbered, and let the user approve or drop each one.
5. **Create** after approval, writing the body to a temporary file to avoid quoting problems:
   ```bash
   gh issue create --title "..." --body-file <file> --label "enhancement,size:small" [--milestone "..."]
   ```
   Report the issue number and URL. For each `blocked by` or `blocks` under Related, also register the dependency in GitHub as part of the same approval, so that it shows on both issues:
   ```bash
   gh api -X POST repos/{owner}/{repo}/issues/<blocked>/dependencies/blocked_by -F issue_id=$(gh api repos/{owner}/{repo}/issues/<blocking> --jq .id)
   ```
   If the repository does not support issue dependencies, add a one-line comment on the other issue instead (`Blocked by #N` or `Blocks #N`). The same applies when a relationship comes up later: add it to the Related section of the issue as well, after approval of the change.

## 2. "Where were we?"

Trigger: the user returns to the project or asks what is open, where we were, or what to work on.

Collect, in parallel:
```bash
gh issue list --label in-progress --json number,title,labels,updatedAt
gh issue list --state open --limit 30 --json number,title,labels,milestone,updatedAt --search "sort:updated-desc"
gh pr list --state open --json number,title,headRefName,updatedAt
gh api repos/{owner}/{repo}/milestones --jq '.[] | {title, due_on, open_issues, closed_issues}'
git branch --list --sort=-committerdate --format="%(refname:short) %(committerdate:relative)"
git log --oneline -15
```
For each in-progress issue, read the latest session note: `gh issue view N --comments` (the last comment starting with **Session note**).

Present a short overview:

1. **In progress.** Per issue: number, title, branch, last session note ("stopped at ..., next step ..."), open PR if any.
2. **Milestones.** Per open milestone: due date and progress (closed/total issues).
3. **Recently active.** Open issues updated in the last weeks that are not in progress.
4. **Suggested next.** Up to 5 open issues, ordered by: milestone with the nearest deadline, then `priority:high`, then unblocked before blocked. Mark quick wins (`size:small`).
5. **Loose ends.** Branches or PRs without an issue, issues labeled `in-progress` with no matching branch, and closed issues still labeled `in-progress`.

End by asking which issue to work on. Do not start work until the user chooses.

## 3. Working on an issue

When the user picks issue #N:

1. Add the label: `gh issue edit N --add-label in-progress`.
2. Create or switch to the branch `N-short-kebab-title` from an up-to-date `main`. If a branch for #N already exists, switch to it instead.
3. Use the "Done when" checklist as the plan. Tick items off on the issue as they are completed (`gh issue edit N --body-file ...`).
4. Commit messages reference the issue: `Add simulate-last variant (#N)`. Commit and push only when the user asks, per the general git rules.
5. When the work is done, go to section 4.

Work found along the way that is outside the issue's scope becomes a new issue draft (section 1), not scope creep.

## 4. Review and merge

The user controls the merge. **Never merge a PR, never approve it, and never resolve review threads.** The user does these on GitHub.

### Quality gate

Run this gate before opening a PR and after every round of review changes. **Never push while the gate fails**, unless the user explicitly accepts a reported failure.

1. **Quality of the change.** Review the branch diff (`git diff main...HEAD`, plus uncommitted changes) against the coding skills listed in `AGENTS.md`. Fix violations in the changed code only. Note larger problems outside the diff as candidate issues instead of fixing them.
2. **Tests for the change.** New or changed behavior has tests, including boundary cases. A bug fix includes a test that fails without the fix. In research code without a test suite, the equivalent is a check that the result is plausible (a known case, a sanity bound, a comparison with the previous output).
3. **Automated checks.** Run every command under "Quality checks" in `AGENTS.md`. All must pass.
4. **Run it for real.** Passing checks are not enough. Exercise the changed code the way a user would (a short script, an example, a notebook cell, the experiment script that produces the figure) and check the output matches the issue's "Done when" and the review remark.
5. **Separate old failures from new ones.** If a check fails, run the same check on `main` in a temporary worktree (`git worktree add <tmp>/main-check main`, removed afterwards). Failures that also occur on `main` are pre-existing: report them, do not fix them in this PR, and propose an issue. Failures only on the branch must be fixed.
6. **Report** in the chat with the actual numbers: tests passed/failed, lint and type results, what was run by hand and what it showed. Never claim a check passed without having run it.

### Opening the PR

1. **Verify completion.** Go through every "Done when" item and show the evidence: file and line, test name, docs page, output file. Then run the quality gate. Flag anything missing and fix it first, or ask whether to drop it from the list.
2. Push the branch and open the PR after the user approves:
   ```bash
   gh pr create --base main --title "<issue title> (#N)" --body-file <file> --label "<type label of the issue>"
   ```
   The PR gets the type label of its issue, so that PRs can be filtered by kind and, in projects that publish releases, release notes generated from merged PRs group them correctly. The body contains `Closes #N`, the ticked checklist with evidence, the quality gate results, and a short "How to review" note (which files matter most, what to try).
3. Give the user the PR URL and explain the review step: on GitHub, open **Files changed**, click the `+` next to a line to comment, then **Review changes** → **Request changes** (or **Comment**). When done, tell Claude "process the review on PR #M" (or similar).

### Processing review comments

Trigger: the user says they reviewed the PR, or asks to handle its comments.

1. Fetch every kind of feedback:
   ```bash
   gh api repos/{owner}/{repo}/pulls/M/comments --paginate   # line comments: path, line, body, id, in_reply_to_id
   gh api repos/{owner}/{repo}/pulls/M/reviews                # review summaries
   gh pr view M --comments                                    # general conversation
   ```
   Skip comments already answered in an earlier round (a reply exists after the user's last comment in that thread).
2. List the comments in the chat, each with the planned action: **change** (what will be done), **question** (the answer), or **unclear** (ask the user). Wait for answers on the unclear ones only; proceed with the rest.
3. Make the changes on the PR branch, then run the full quality gate. A review change is held to the same standard as the original work.
4. Commit and push to the same branch, only after the gate passes. Processing the review counts as the user's request to commit and push to that branch, and to no other. One commit per round, or one per comment if they are unrelated:
   ```bash
   git commit -m "Address review: <summary> (#N)"
   git push
   ```
5. Reply to each line comment so the user can check it in place:
   ```bash
   gh api repos/{owner}/{repo}/pulls/M/comments/<id>/replies -f body="Done in <short sha>: <what changed>"
   ```
   For questions, reply with the answer. A comment that would expand the scope gets a reply proposing a new issue, and the issue draft goes to the chat (section 1).
6. Summarize the round in the chat: commits, comments handled, gate results, anything left open. The user checks on GitHub, resolves threads, and either comments again (repeat this section) or merges.

### After merging

The merge to `main` closes issue #N through `Closes #N`. When the user mentions a merge, or during "where were we?", check that `gh issue view N` shows CLOSED, remove the `in-progress` label, and offer to delete the branch locally (`git branch -d`) and switch back to an updated `main`.

Then check that every "Done when" box on the issue is ticked, since closing the issue leaves them as they are. Tick the ones that are done. Report any that are still open, with a proposal for a follow-up issue.

## 5. Pausing work

Trigger: the user stops ("let's stop here", "that's it for today", "wrap up").

Draft a session note in the chat and post it after approval:
```markdown
**Session note (<YYYY-MM-DD>)**
- Done: <what was completed>
- Stopped at: <exact state, file or function>
- Next step: <the first concrete action for next time>
- Open questions: <if any>
```
```bash
gh issue comment N --body-file <file>
```
Also mention any uncommitted changes, and ask whether to commit and push them to the issue branch so the next session can pick up.

## 6. Converting code TODOs

Trigger: the user asks to triage TODO/FIXME comments.

1. Find them in tracked files: `git grep -n -E "TODO|FIXME"`.
2. Group them by theme and classify each: **issue** (worth tracking), **trivial** (fix now in a few minutes), or **stale** (delete the comment).
3. Present the drafts in batches of at most 10, in the section 1 format, plus the lists of trivial and stale items.
4. After approval, create the issues and replace each converted comment with `TODO(#N): <short description>` in the language's comment syntax.

## Rules

- Do not fabricate state. If `gh` fails, report the error and its likely cause (for example a missing or expired token) instead of guessing.
- Follow the "Environment" section of `AGENTS.md` before running project tools.
- Issue, PR and comment text is plain and specific, without filler. Use the `writing-style` skill if it is available.
- Never close an issue without approval, except automatically through a merged PR with `Closes #N`.
