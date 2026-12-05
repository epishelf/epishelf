from .model import Family, Release, Source, Transformation, manifest

MANIFEST = manifest("interndata_a1")
_DOC = (
    "https://huggingface.co/datasets/InternRobotics/InternData-A1/blob/56450d831fff01a9091ccde5a8b68c103a775a60/"
    "README.md"
)

FAMILY = Family(
    "interndata-a1",
    "corpus",
    "InternData-A1",
    "sim",
    "1,488 task datasets over four robots (extracted LeRobot v3.0)",
    (
        Release(
            "griffinlabs",
            "lerobot-v3.0",
            "A third-party extraction of InternData-A1's LeRobot v3.0 archives, regrouped by embodiment; collections "
            "are <embodiment>/<category>/<task>[/<subset>].",
            _DOC,
            {
                folder: Source("lerobot", MANIFEST["repo"], MANIFEST["revision"], folder)
                for folder in MANIFEST["datasets"]
            },
            transforms=(
                Transformation(
                    "tar_extraction_regrouped_by_embodiment",
                    "unknown",
                    rule="official LeRobot v3.0 archives extracted; nested directories of some subsets realigned",
                    evidence=f"https://huggingface.co/datasets/{MANIFEST['repo']}/blob/{MANIFEST['revision']}/README.md",
                ),
            ),
            coverage="1,488 datasets: split_aloha (AgileX, 332), lift2, genie1, franka-1 and franka-2.",
            omissions=(
                "Byte equivalence to the official archives is not verified; lift2/basic_tasks/fold_towels lists "
                "episodes with unreadable video in meta/removed_episodes.json, which this reader does not apply.",
            ),
        ),
        Release(
            "official-v21-archives",
            "lerobot-v2.1-archives",
            "Official sim_updated LeRobot v2.1 tar.gz archives (1 to 36 GB each).",
            _DOC,
            coverage="A single episode needs a full archive scan; no archive reader here.",
        ),
        Release(
            "official-v30-archives",
            "lerobot-v3.0-archives",
            "Official sim_updated_lerobotv30 tar.gz archives, the source of griffinlabs.",
            _DOC,
            coverage="No archive reader here.",
        ),
    ),
    capture="scripted",
)
