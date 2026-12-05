"""Test tiers: everything under tests/ runs in CI, except tests/e2e (real Hub data), which runs with --e2e."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--e2e", action="store_true", help="run tests/e2e: real Hub downloads, a few hundred MB")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--e2e"):
        return
    skip = pytest.mark.skip(reason="real-data end-to-end test: run with --e2e (make e2e)")
    for item in items:
        if "e2e" in item.keywords:
            item.add_marker(skip)
