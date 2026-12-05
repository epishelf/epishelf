"""Regenerate the pinned Hub manifests behind multi-repository and multi-folder catalog families.

    uv run python scripts/maintenance/pin_hub_manifests.py interndata-a1 robocoin so100 unifolm-wbt hifi-umi-2k

interndata-a1: every LeRobot dataset folder (a folder holding meta/info.json) of the extracted LeRobot v3.0 copy of
InternData-A1 at a fixed revision. robocoin: the current head of every RoboCOIN repository whose robot is an AgileX
Cobot Magic (`Cobot_Magic_*`, `Agilex_Cobot_Magic_*`). so100: the current head of every community repository in
MolmoAct2's SO-100/101 list, and the ones no longer reachable. unifolm-wbt: the current head of every Unitree
`G1_WBT_*` repository, the folder holding its meta/info.json, and which of them Unitree's UnifoLM-WBT collection lists.
hifi-umi-2k: every LeRobot dataset folder of HiFi-UMI-2K at a fixed revision. Re-pinning changes the catalog; review
the diff.
"""

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import HfApi

MANIFESTS = Path(__file__).resolve().parents[2] / "src/epishelf/catalog/manifests"
INTERNDATA = ("griffinlabs/InternData-A1-LeRobot-v3.0-by-embodiment", "c621c2e12e1f4aaa634f3d89e3573ca969087235")
ROBOCOIN_PREFIXES = ("Cobot_Magic_", "Agilex_Cobot_Magic_")
SO100 = ("allenai/MolmoAct2-SO100_101-Dataset", "f6e8e7dec5f69a3d82a6d0ab3052373f69f4a1a1")
UNIFOLM_WBT = "unitreerobotics/unifolm-wbt-dataset-69a8fddf623895884e663d0f"  # the Hub collection
HIFI_UMI = ("simple-world-lab/HiFi-UMI-2K", "a53b7b5784afdd50b2fda9195c9f724ef75ffdaf")
TRANSIENT = {429, 500, 502, 503, 504}  # rate limit and server errors: retried, never recorded as unavailable


def interndata():
    repo, revision = INTERNDATA
    tree = HfApi().list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True)
    folders = sorted(e.path.removesuffix("/meta/info.json") for e in tree if e.path.endswith("/meta/info.json"))
    return "interndata_a1.json", {
        "repo": repo,
        "revision": revision,
        "upstream": "InternRobotics/InternData-A1",
        "datasets": folders,
    }


def robocoin():
    api = HfApi()
    names = sorted(
        d.id for d in api.list_datasets(author="RoboCOIN") if d.id.split("/")[1].startswith(ROBOCOIN_PREFIXES)
    )
    return "robocoin.json", {"repos": {name: api.dataset_info(name).sha for name in names}}


def so100():
    from huggingface_hub import hf_hub_download

    repo, revision = SO100
    names = json.loads(
        Path(hf_hub_download(repo, "repo_list.json", repo_type="dataset", revision=revision)).read_text()
    )
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    def head(name, attempts=6):
        for attempt in range(attempts):
            try:
                return api.dataset_info(name).sha
            except HfHubHTTPError as error:
                status = getattr(error.response, "status_code", None)
                if isinstance(error, (RepositoryNotFoundError, GatedRepoError)) or status not in TRANSIENT:
                    raise
                time.sleep(min(300, 15 * 2**attempt))  # rate limit or server error: wait and retry
        raise RuntimeError(f"{name}: the Hub kept failing; the manifest is left unchanged")

    api, repos, unavailable = HfApi(), {}, {}
    for name in (n.removeprefix("lerobot:") for n in names):
        try:
            repos[name] = head(name)
        except (RepositoryNotFoundError, GatedRepoError) as error:  # deleted, renamed, private or gated since listed
            unavailable[name] = type(error).__name__
        # Any other failure aborts before the manifest is rewritten.
    return "so100.json", {
        "list": {"repo": repo, "revision": revision, "file": "repo_list.json"},
        "repos": repos,
        "unavailable": unavailable,
    }


def _lerobot_folders(api, repo, revision):
    """Folders of a repository holding meta/info.json ('' for its root)."""
    tree = api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True)
    return sorted(e.path.removesuffix("meta/info.json").rstrip("/") for e in tree if e.path.endswith("meta/info.json"))


def unifolm_wbt():
    api = HfApi()
    names = sorted(
        d.id for d in api.list_datasets(author="unitreerobotics") if d.id.split("/")[1].startswith("G1_WBT_")
    )
    listed = {item.item_id for item in api.get_collection(UNIFOLM_WBT).items}
    repos, folders = {}, {}
    for name in names:
        repos[name] = api.dataset_info(name).sha
        (folder,) = _lerobot_folders(api, name, repos[name])  # one dataset per repository
        if folder:
            folders[name] = folder
    return "unifolm_wbt.json", {
        "collection": UNIFOLM_WBT,
        "repos": repos,
        "folders": folders,
        "outside_collection": sorted(set(names) - listed),
    }


def hifi_umi():
    repo, revision = HIFI_UMI
    return "hifi_umi_2k.json", {
        "repo": repo,
        "revision": revision,
        "datasets": _lerobot_folders(HfApi(), repo, revision),
    }


FAMILIES = {
    "interndata-a1": interndata,
    "robocoin": robocoin,
    "so100": so100,
    "unifolm-wbt": unifolm_wbt,
    "hifi-umi-2k": hifi_umi,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", nargs="+", choices=tuple(FAMILIES))
    for family in parser.parse_args().family:
        filename, manifest = FAMILIES[family]()
        (MANIFESTS / filename).write_text(json.dumps(manifest, indent=1) + "\n")
        print(filename, len(manifest.get("datasets", manifest.get("repos"))))


if __name__ == "__main__":
    main()
