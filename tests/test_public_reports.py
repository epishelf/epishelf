"""Published evidence must not identify the machine that produced it."""

import json
import re
from pathlib import Path

import pytest


@pytest.mark.parametrize("path", sorted((Path(__file__).parents[1] / "reports").glob("*.json")), ids=lambda p: p.name)
def test_reports_are_redacted(path):
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"host", "hostname"}:
                    assert item in {None, "<HOST>"}, path.name
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            assert not re.search(r"/(?:mnt|home|Users)/", value), path.name

    check(json.loads(path.read_text()))
