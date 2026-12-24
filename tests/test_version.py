from importlib.metadata import version

import simpyjobshop


def test_version_matches_package_metadata():
    assert simpyjobshop.__version__ == version("simpyjobshop")
