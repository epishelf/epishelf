"""Write the documentation blocks generated from the catalog: README's badges and maintained tables, docs/catalog.md
(maintained, families, releases, recipes), each family page's releases and checks, and each recipe page's stages. A block is the text between
`<!-- generated:NAME -->` and `<!-- /generated:NAME -->`; everything else is written by hand.

    uv run python scripts/maintenance/render_docs.py          # rewrite the blocks
    uv run python scripts/maintenance/render_docs.py --check  # exit 1 if a block is out of date
"""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import quote

from epishelf import catalog, families, recipes
from epishelf.catalog import maintained

ROOT = Path(__file__).resolve().parents[2]
KINDS = {
    "benchmark": ("Benchmark training data", "Data for training policies evaluated on a closed-loop benchmark."),
    "corpus": ("Training corpora", "Corpora for training mixtures, without a prescribed evaluation."),
    "annotations": ("Annotations", "Labels over other datasets' episodes."),
}
CORPUS_GROUPS = {  # Training corpora, by who produced the actions (Family.capture) and Family.domain
    "ego": ("Ego", "People's own hands recorded from a head-worn camera, without a robot."),
    "umi": ("UMI", "People holding a device that stands in for a robot's end effector, without a robot."),
    "teleop": ("Teleop", "People driving a real robot."),
    "sim": ("Simulation", "Recorded in simulation, by people or by planners and policies."),
}
EVIDENCE = {"reference": "reference only", "reader": "reader", "sampled": "sampled"}


def _page(family):
    return f"families/{family.key}.md"


def _link(text, url):
    return f"[{text}]({url})"


def _collections(release):
    names = release.collections
    if not names:
        return "—"
    shown = ", ".join(f"`{n}`" for n in names[:5])
    return shown if len(names) <= 5 else f"{len(names):,}: {shown}, …"


def _sources(release):
    repos = list(dict.fromkeys(s.repo for s in release.sources.values()))
    if not repos:
        return _link("document", release.source_document)
    if len(repos) > 3:
        return f"{len(repos):,} repositories ({_link('document', release.source_document)})"
    links = []
    for repo in repos:
        sources = [s for s in release.sources.values() if s.repo == repo]
        url = (
            sources[0].url
            if len(sources) == 1
            else f"https://huggingface.co/datasets/{repo}/tree/{sources[0].revision}"
        )
        links.append(_link(repo.removeprefix("http://"), url))
    return "<br>".join(links)


def _family_table(rows, prefix):
    out = ["| Family | Domain | Releases | Data |", "| --- | --- | --- | --- |"]
    for f in rows:
        releases = ", ".join(f"**`{n}`**" if r.maintained else f"`{n}`" for n, r in f.releases.items())
        out.append(f"| {_link(f.title, prefix + _page(f))} | {f.domain} | {releases} | {f.summary} |")
    return out + [""]


def corpus_group(family):
    """The Training corpora group of a corpus family: ego, umi, sim (domain sim, any capture), or teleop (real)."""
    if family.capture in ("ego", "umi"):
        return family.capture
    if family.domain == "sim":
        return "sim"
    if family.capture == "teleop" and family.domain == "real":
        return "teleop"
    raise ValueError(f"{family.key}: no Training corpora group for capture {family.capture} in domain {family.domain}")


def family_tables(prefix=""):
    """Catalog tables: one per kind, a row per family; Training corpora in one table per group."""
    out = []
    for kind, (title, about) in KINDS.items():
        rows = [f for f in families.values() if f.kind == kind]
        out += [f"### {title}", "", about, ""]
        if kind != "corpus":
            out += _family_table(rows, prefix)
            continue
        groups = {f.key: corpus_group(f) for f in rows}
        for group, (heading, caption) in CORPUS_GROUPS.items():
            members = [f for f in rows if groups[f.key] == group]
            out += [f"#### {heading}", "", caption, "", *_family_table(members, prefix)]
    return "\n".join(out).rstrip()


def _mixture(recipe, stage):
    """`<recipe short name>: <stage title>`: the recipe title up to its parenthesis."""
    return f"{recipe.title.split(' (')[0]}: {stage.title}"


PURPOSES = {
    "fine-tuning": ("Fine-tuning datasets", "Data to fine-tune a policy on, commonly for a benchmark."),
    "pre-training": ("Pre-training datasets", "Data to pre-train on: a corpus, or a published checkpoint's mixture."),
}


def maintained_tables(prefix=""):
    """The maintained set by purpose: the releases listed directly, then the mixtures with their releases."""
    out = []
    for purpose, (title, caption) in PURPOSES.items():
        out += [f"### {title}", "", caption, ""]
        listed = maintained.releases(purpose)
        if listed:
            out += ["| Dataset | Release | Format | Domain |", "| --- | --- | --- | --- |"]
            for r in listed:
                f = families[r.family]
                out.append(f"| {_link(f.title, prefix + _page(f))} | `{r.name}` | {r.format} | {r.domain} |")
            out.append("")
        mixed = maintained.mixtures(purpose)
        if mixed:
            out += ["| Mixture | Releases |", "| --- | --- |"]
            for recipe, stage in mixed:
                releases = ", ".join(
                    _link(f"`{a}`", prefix + _page(families[a.split("/")[0]]))
                    for a in maintained.mixture_releases(stage)
                )
                out.append(f"| {_link(_mixture(recipe, stage), f'{prefix}recipes/{recipe.key}.md')} | {releases} |")
            out.append("")
    return "\n".join(out).rstrip()


def _plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def readme_maintained():
    """README's maintained tables and a sentence on what else the catalog records."""
    total = sum(len(f.releases) for f in families.values())
    others = total - len(maintained.reasons())
    recipes_left = sum(not r.maintained_stages for r in recipes.values())
    return (
        maintained_tables("docs/")
        + f"\n\nThe [catalog](docs/catalog.md) also records {_plural(others, 'more release')} "
        f"({len(families)} families in all) and {_plural(recipes_left, 'more recipe')} as they were when added: "
        "documented the same way, read the same way where a reader exists, and not followed."
    )


def _maintained_cell(release):
    """The purposes a release is maintained for on a family page, with the recipe page of a mixture; — if none."""
    out = []
    for why in release.maintained_because:
        purpose, _, mixture = why.partition(": ")
        if mixture:
            recipe = recipes[mixture.split("/")[0]]
            purpose += f" ({_link(recipe.title.split(' (')[0], f'../recipes/{recipe.key}.md')})"
        out.append(purpose)
    return ", ".join(out) or "—"


def releases_block(family):
    out = [
        "| Release | Format | Collections | Source | Evidence | Maintained |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in family.releases.values():
        evidence = EVIDENCE[r.evidence] if r.evidence != "sampled" else "[sampled](#checks)"
        out.append(
            f"| `{r.name}` | {r.format} | {_collections(r)} | {_sources(r)} | {evidence} | {_maintained_cell(r)} |"
        )
    out.append("")
    out += [f"- `{r.name}`: {r.note}" for r in family.releases.values()]
    return "\n".join(out)


def checks_block(family):
    out = []
    for r in family.releases.values():
        for c in r.checks:
            scope = f" ({', '.join(f'`{n}`' for n in c.collections)})" if c.collections else ""
            report = f" [Report](../../{c.report})." if c.report else ""
            out.append(f"- `{r.name}`{scope}: {c.summary}{report}")
    unchecked = [f"`{r.name}`" for r in family.releases.values() if r.evidence == "reader"]
    if unchecked:
        out.append(f"- Reader scope only, nothing sampled: {', '.join(unchecked)}.")
    return "\n".join(out) or "No release of this family has a reader here."


def _release_link(address):
    family = families[address.split("/")[0]]
    return _link(f"`{address}`", f"../families/{family.key}.md")


def recipe_block(recipe):
    """A recipe's stages: how each mixes its inputs, the releases that correspond to them, and the result."""
    out = []
    for stage in recipe.stages:
        out += [f"### {stage.title}", ""]
        if stage.name in recipe.maintained_stages:
            out += ["[Maintained](../catalog.md#maintained): the releases below are kept working with this stage.", ""]
        out += [stage.sampling, ""]
        out += ["| Input | What the code reads | Release | Match | Gap |", "| --- | --- | --- | --- | --- |"]
        for use in stage.uses:
            releases = ", ".join(_release_link(a) for a in use.releases) or "—"
            out.append(f"| {_link(use.input, use.evidence)} | {use.reads} | {releases} | {use.match} | {use.gap} |")
        out += ["", f"Result ({stage.evaluation}): {stage.result or 'none reported'}.", ""]
    if recipe.outside:
        out += ["### Outside the catalog", ""] + [f"- {x}" for x in recipe.outside] + [""]
    return "\n".join(out).rstrip()


def recipes_table(prefix=""):
    out = ["| Recipe | Stages | Inputs | Releases | Maintained |", "| --- | --- | --- | --- | --- |"]
    for r in recipes.values():
        uses = [u for s in r.stages for u in s.uses]
        releases = {a for u in uses for a in u.releases}
        kept = ", ".join(r.stage(name).title for name in r.maintained_stages) or "—"
        out.append(
            f"| {_link(r.title, f'{prefix}recipes/{r.key}.md')} | {len(r.stages)} | {len(uses)} | {len(releases)} "
            f"| {kept} |"
        )
    return "\n".join(out)


def evidence_block():
    """Every release's evidence level, its number of checks and the reports they cite."""
    out = ["| Release | Evidence | Checks | Reports | Maintained |", "| --- | --- | --- | --- | --- |"]
    for f in families.values():
        for r in f.releases.values():
            reports = sorted({c.report for c in r.checks if c.report})
            cited = ", ".join(_link(Path(p).stem, f"../{p}") for p in reports) or "—"
            out.append(
                f"| {_link(r.address, _page(f) + '#checks')} | {EVIDENCE[r.evidence]} | {len(r.checks)} | {cited} "
                f"| {'yes' if r.maintained else '—'} |"
            )
    return "\n".join(out)


BADGES = (
    "[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)",
    "[![PyPI](https://img.shields.io/pypi/v/epishelf?logo=pypi&logoColor=white&cacheSeconds=3600)](https://pypi.org/project/epishelf/)",
    "[![CI](https://github.com/epishelf/epishelf/actions/workflows/ci.yml/badge.svg?branch=main)]"
    "(https://github.com/epishelf/epishelf/actions/workflows/ci.yml)",
    "[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)",
)


def badges():
    """README's badge row, with the maintained and catalogued release counts (one block, so the row stays one
    paragraph)."""
    total = sum(len(f.releases) for f in families.values())
    count = f"{len(maintained.reasons())} maintained · {total} catalogued"
    catalog = f"[![Datasets: {count}](https://img.shields.io/badge/datasets-{quote(count)}-087E8B)](docs/catalog.md)"
    return "\n".join((*BADGES, catalog))


def catalog_page():
    total = sum(len(f.releases) for f in families.values())
    readable = sum(r.readable for f in families.values() for r in f.releases.values())
    sources = sum(1 for _ in catalog.sources())
    return (
        f"{len(families)} families, {total} releases ({readable} with a reader), {sources:,} pinned sources. "
        "Maintained releases are in bold.\n\n" + family_tables()
    )


def blocks():
    """{path: {block name: text}}."""
    out = {
        "README.md": {
            "badges": badges(),
            "maintained": readme_maintained(),
        },
        "docs/catalog.md": {
            "maintained": maintained_tables(),
            "catalog": catalog_page(),
            "evidence": evidence_block(),
            "recipes": recipes_table(),
        },
    }
    for f in families.values():
        out["docs/" + _page(f)] = {"releases": releases_block(f), "checks": checks_block(f)}
    for r in recipes.values():
        out[f"docs/recipes/{r.key}.md"] = {"recipe": recipe_block(r)}
    return out


def render(text, values, path):
    for name, value in values.items():
        pattern = re.compile(rf"(<!-- generated:{name} -->\n)(?:.*?\n)?(<!-- /generated:{name} -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"{path}: no generated:{name} block")
        text = pattern.sub(lambda m: m[1] + value + "\n" + m[2], text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", nargs="+", help="render only these files")
    stale = []
    args = parser.parse_args()
    for path, values in blocks().items():
        if args.only and path not in args.only:
            continue
        file = ROOT / path
        if not file.is_file():
            raise SystemExit(f"{path}: missing")
        text = file.read_text()
        rendered = render(text, values, path)
        if rendered != text:
            stale.append(path)
            if not args.check:
                file.write_text(rendered)
    if args.check and stale:
        print("Out of date (run scripts/maintenance/render_docs.py):", *stale, sep="\n  ", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
