"""The documentation agrees with the catalog: generated blocks are current, links resolve, every family has a page
naming its published results, and no file uses an internal name."""

import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

from epishelf import families

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _render():
    spec = importlib.util.spec_from_file_location("render_docs", ROOT / "scripts/maintenance/render_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_blocks_are_current():
    render = _render()
    stale = [
        path
        for path, values in render.blocks().items()
        if render.render((ROOT / path).read_text(), values, path) != (ROOT / path).read_text()
    ]
    assert not stale, f"run scripts/maintenance/render_docs.py: {stale}"


def test_every_family_has_a_page_with_its_published_results():
    for family in families.values():
        page = (ROOT / "docs/families" / f"{family.key}.md").read_text()
        missing = [r.url for r in family.reported_results() if r.url not in page]
        assert not missing, (family.key, missing)
    pages = {p.stem for p in (ROOT / "docs/families").glob("*.md")}
    assert pages == set(families)


def test_maintained_fine_tuning_families_state_their_standard_training_data():
    from epishelf.catalog import maintained

    keys = {release.address.split("/")[0] for release in maintained.releases("fine-tuning")}
    assert keys
    missing = [
        key
        for key in sorted(keys)
        if not re.search(r"^## Standard training data$", (ROOT / "docs/families" / f"{key}.md").read_text(), re.M)
    ]
    assert not missing, f"no '## Standard training data' section: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(page):
    text = re.sub(r"```.*?```|<!--.*?-->", "", page.read_text(), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        assert (page.parent / target.split("#")[0]).exists(), f"{page.name}: {target}"


def test_reader_options_match_the_readers():
    from epishelf.dataset import BACKENDS, FILE_SETS, _reader_class, _reader_options

    text = (ROOT / "docs/formats.md").read_text()
    table = text[text.index("| Backend | Reader options |") :].split("\n\n")[0].splitlines()[2:]
    documented = {}
    for row in table:
        backends, options = row.strip("|").split("|")
        for backend in re.findall(r"`([^`]+)`", backends):
            documented[backend] = set(re.findall(r"`([a-z_]+)`", options))
    assert documented.keys() == {*BACKENDS, *(f"{b}-files" for b in FILE_SETS)}
    for backend, options in documented.items():
        cls, fixed = _reader_class(backend)
        assert options == _reader_options(cls) - fixed.keys() - {"episodes"}, backend


def test_no_internal_names():
    names = ("pou" + "nce", "wo" + "rv")
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    for name in listed.stdout.splitlines():
        if not (ROOT / name).is_file():
            continue
        try:
            text = (ROOT / name).read_text().lower()
        except UnicodeDecodeError:  # binary
            continue
        assert not [n for n in names if n in text], name


def test_evidence_lives_in_the_catalog_page():
    assert not (ROOT / "docs" / "evidence").with_suffix(".md").exists()  # folded into catalog.md
    text = (ROOT / "docs/catalog.md").read_text()
    assert "## Evidence" in text and "<!-- generated:evidence -->" in text


def test_no_support_level_beyond_evidence():
    word = "cert" + "if"
    listed = subprocess.run(["git", "ls-files", "*.md", "*.py"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    for name in listed.stdout.splitlines():
        if name.startswith("reports/") or not (ROOT / name).is_file():
            continue
        assert word not in (ROOT / name).read_text().lower(), name
