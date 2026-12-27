# AGENTS.md

Project settings for AI coding agents working on SimPyJobShop. The generic workflow is in the `project-issues` skill (`.claude/skills/project-issues/SKILL.md`); this file holds what is specific to this repository.

## Project

SimPyJobShop is a Python library for stochastic scheduling with constraint programming (OR-Tools via `pyjobshop`) and simulation. It is published as a library. Research that uses it (experiments, papers) lives in separate repositories that import a pinned version of `simpyjobshop`, so experiment and paper work is not tracked here. An example from a paper that belongs in the docs counts as `documentation`.

## Extra type labels

None. Use the base set: `bug`, `enhancement`, `documentation`, `refactor`.

## Coding skills

Changed Python code must follow these skills in `.claude/skills/`:

- `cognitive-load` (tie-breaker when other rules make code harder to follow)
- `python-clean-code`, with `python-clean-names`, `python-clean-functions`, `python-clean-comments`, `python-clean-general`
- `python-clean-tests` for tests
- `python-boy-scout` for small cleanups, limited to the touched code
- `writing-style` for docs, issues and PR text
- Notebooks count as both: markdown cells follow `writing-style`, code cells follow the Python skills above

## Quality checks

Run from the repository root. All must pass before a push.

```bash
uv run pre-commit run --files $(git diff --name-only main...HEAD)   # ruff --fix, ruff-format, mypy
uv run pytest                                                        # full suite; warnings are errors
```

- If pre-commit cannot run, run the tools directly: `uv tool run ruff@<rev in .pre-commit-config.yaml> check <files>`, the same with `format --check`, and `uv run --with mypy mypy simpyjobshop`.
- If `docs/` or `mkdocs.yml` changed: `uv run --group docs mkdocs build --strict`.
- Notebooks in `docs/` are linted and formatted by ruff too (`extend-include = ["*.ipynb"]`).

## Environment

- Python 3.10 to 3.12. Python 3.13+ is not supported yet: `ortools` has no wheels for 3.14, so `uv` must not pick it.
- `.gitattributes` makes git store and check out text files with LF line endings on every platform.

### Maintainer setup: Windows host, OneDrive folder, Linux sandbox

These notes only apply when the project folder is on OneDrive on Windows and an agent works on it from a Linux sandbox. Skip them otherwise.

- Never let `uv` use the project's `.venv`: it deletes the Windows environment. Set these before running `uv`:
  ```bash
  export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/simpyjobshop"
  export UV_LINK_MODE=copy
  export UV_PYTHON=3.12
  ```
- Files last written on Windows may still have CRLF line endings. Git normalizes them on commit; if a diff shows every line as changed, run `git add --renormalize <file>`.
- Git on the OneDrive folder sometimes fails with `nonexistent object`, `bad tree object`, `Error building trees` or `did not send all necessary objects`. The objects are written but not readable yet. Retry the command. If a commit failed only at the ref update, check the object with `git cat-file -p <sha>`, compare its tree with the index, and set the branch with `git update-ref refs/heads/<branch> <sha> <old-sha>`. Run `git fsck --no-dangling` afterwards.
- The installed git pre-commit hook comes from Windows and cannot run in a sandbox. Run the hooks with `uv run pre-commit run --files ...` before committing, then commit with `--no-verify`.
- GitHub access in a sandbox needs a token from the host: `sbx secret set github --sandbox "$SANDBOX_NAME" -t "$(gh auth token)" -f`. A `401 Bad credentials` from `gh` that persists means it is missing or expired. Single requests sometimes fail with a 401 while others succeed: retry first, and use `gh api` (REST) if GraphQL calls such as `gh issue list` keep failing.

## Releases

Not set up yet; planned for milestone `v0.1.0`. Intended setup: semantic versioning (0.x while alpha), version only in `pyproject.toml` (`uv version --bump ...`), tags `vX.Y.Z`, GitHub Releases with generated notes, publishing to PyPI through a GitHub Actions workflow with trusted publishing, a TestPyPI trial first. The user creates the release; agents prepare the version bump PR.
