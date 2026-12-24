"""
Checks that a wheel contains exactly the Python files of the package that
git tracks: no subpackage missing, nothing extra.

Usage: python .github/scripts/check_wheel.py dist/simpyjobshop-*.whl
"""

import subprocess
import sys
import zipfile

PACKAGE = "simpyjobshop"


def tracked_package_files() -> set[str]:
    git_ls_files = subprocess.run(
        ["git", "ls-files", f"{PACKAGE}/*.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(git_ls_files.stdout.splitlines())


def wheel_package_files(wheel_path: str) -> set[str]:
    with zipfile.ZipFile(wheel_path) as wheel:
        return {name for name in wheel.namelist() if ".dist-info/" not in name}


def main(wheel_path: str) -> int:
    expected = tracked_package_files()
    actual = wheel_package_files(wheel_path)

    for path in sorted(expected - actual):
        print(f"Missing from the wheel: {path}")
    for path in sorted(actual - expected):
        print(f"Unexpected in the wheel: {path}")

    if expected != actual:
        return 1

    print(f"The wheel contains all {len(actual)} package files.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
