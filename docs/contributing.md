# Contributing

Thanks for your interest in improving SimPyJobShop.

This page describes a practical workflow for proposing changes,
running checks, and contributing documentation or code.

## 1. Fork and clone

Fork the repository on GitHub, then clone your fork locally.

```bash
git clone https://github.com/<your-username>/SimPyJobShop.git
cd SimPyJobShop
```

If you contribute directly without a fork, clone the main repository URL
instead.

## 2. Set up a development environment

Install dependencies with `uv`.

```bash
uv sync --all-groups
```

If you do not use `uv`, create a virtual environment first and install the
project plus development dependencies.

## 3. Install pre-commit hooks

Install hooks once so formatting and lint checks run automatically.

```bash
uv run pre-commit install
```

You can run all hooks manually with:

```bash
uv run pre-commit run --all-files
```

## 4. Run tests

Run the test suite before opening a pull request.

```bash
uv run pytest
```

For coverage output:

```bash
uv run pytest --cov=. --cov-report=xml
```

## 5. Build documentation

Build docs locally to verify navigation and API pages.

```bash
uv run --group docs mkdocs build --strict
```

For live preview during edits:

```bash
uv run --group docs mkdocs serve
```

## 6. Coding and documentation style

- Keep changes focused and small when possible.
- Add or update tests for behavior changes.
- Use NumPy-style docstrings for public APIs.
- Keep line length and formatting consistent with project tooling.

## 7. Commit and open a pull request

When checks pass:

1. Create a branch for your change.
2. Commit with a clear message.
3. Push the branch to your fork.
4. Open a pull request against `main`.

In your pull request description, explain:

- what changed,
- why it changed,
- and how it was tested.

## 8. Reporting issues

If you found a bug, please open an issue with:

- a minimal reproduction,
- expected behavior,
- observed behavior,
- and your environment details (OS, Python version, package versions).

Clear reproduction steps help maintainers resolve issues quickly.
