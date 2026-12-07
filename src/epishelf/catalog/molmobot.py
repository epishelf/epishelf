from ._papers import hub
from .model import Family, Release, Source, Transformation

REPO, REVISION = "allenai/molmobot-data", "159a5aecaf2ba73855940ad325b477b27d85da73"
PAPER = "https://arxiv.org/abs/2603.16861v3"
MOLMOSPACES = "https://github.com/allenai/molmospaces/blob/735138876887eb64650742631b8dda841dd264bf"
MOLMOBOT_CODE = "https://github.com/allenai/MolmoBot/blob/be82891b50437fb081589fe3be353567241053da"
CONFIGS = {  # config -> (train packages, train shards, val packages, val shards), from the pinned indexes
    "DoorOpeningDataGenConfig": (16998, 394, 104, 1),
    "FrankaPickAndPlaceColorOmniCamConfig": (5341, 92, 115, 1),
    "FrankaPickAndPlaceNextToOmniCamConfig": (58074, 592, 90, 2),
    "FrankaPickAndPlaceOmniCamConfig": (92543, 1598, 239, 2),
    "FrankaPickAndPlaceOmniCamConfig_ObjectBackfill": (26231, 140, 0, 0),
    "FrankaPickOmniCamConfig": (73291, 753, 194, 1),
    "RBY1OpenDataGenConfig": (10522, 120, 22, 1),
    "RBY1PickAndPlaceDataGenConfig": (9905, 70, 27, 2),
    "RBY1PickDataGenConfig": (30750, 205, 51, 2),
}
PAPER_COUNTS = {  # config -> the paper's Table 3 row (task, robot, episodes, hours); matched by task and robot name
    "DoorOpeningDataGenConfig": ("Door-open", "RBY1", "79.0k", 429),
    "RBY1OpenDataGenConfig": ("Open", "RBY1", "46.6k", 192),
    "RBY1PickDataGenConfig": ("Pick", "RBY1", "62.3k", 184),
    "FrankaPickOmniCamConfig": ("Pick", "Franka", "781.8k", 1042),
    "RBY1PickAndPlaceDataGenConfig": ("Pick-and-Place", "RBY1", "14.8k", 58),
    "FrankaPickAndPlaceOmniCamConfig": ("Pick-and-Place", "Franka", "554.2k", 2638),
    "FrankaPickAndPlaceNextToOmniCamConfig": ("PnP Next-To", "Franka", "182.7k", 1022),
    "FrankaPickAndPlaceColorOmniCamConfig": ("PnP Color", "Franka", "28.6k", 138),
}


UNPROCESSED = (  # parts without a trajectory index package; every file sampled from them lacks the post-processing
    "FrankaPickAndPlaceNextToOmniCamConfig train parts 0 and 1 and val part 0, RBY1PickDataGenConfig val, "
    "RBY1PickAndPlaceDataGenConfig val and RBY1OpenDataGenConfig val (NextTo train part 1 and RBY1PickAndPlace val "
    "part 1 were not sampled)"
)


def _source(config: str, split: str) -> Source:
    return Source(
        "molmobot",
        REPO,
        REVISION,
        f"{config}/{split}_shards",
        companions=(f"{config}/{split}_pkgs-00000-of-00001.parquet",),
    )


FAMILY = Family(
    "molmobot",
    "corpus",
    "MolmoBot-Data",
    "sim",
    "Simulated Franka FR3 and Rainbow RB-Y1 manipulation by scripted experts in MolmoSpaces scenes",
    (
        Release(
            "allenai",
            "molmobot-tar-zst",
            "Ai2's MolmoBot-Data: per configuration and split, shard tars of zstd-compressed per-house packages, each "
            "holding HDF5 trajectory files (JSON-per-step actions and joint states, numeric observations, camera "
            "parameters, outcomes) and one H.264 video per trajectory and camera, Franka cameras 624x352 and RB-Y1 "
            "1024x576. The reader opens a split's shards (or an extracted split); JSON fields become one stream per "
            "move group or key; controller semantics stay native.",
            hub(REPO, REVISION),
            {
                f"{config}/{split}": _source(config, split)
                for config, counts in CONFIGS.items()
                for split, packages in (("train", counts[0]), ("val", counts[2]))
                if packages
            },
            transforms=(
                Transformation(
                    "molmospaces_post_processing",
                    "lossless",
                    rule="adds valid_traj_mask and stats/ to each HDF5 file and writes valid_trajectory_index.json "
                    "and aggregated_stats.json per part, without modifying existing data; also video names in "
                    "obs/sensor_data (repair_video_paths.py). Not applied to the parts listed as unprocessed",
                    evidence=f"{MOLMOSPACES}/docs/data_processing.md",
                ),
                Transformation(
                    "molmobot_packaging",
                    "lossless",
                    rule="each house directory of a part and split as one tar compressed with zstd, packed "
                    "contiguously into shard tars indexed by <split>_pkgs parquet (path, shard_id, offset, size, "
                    "inflated_size, part)",
                    evidence=f"{hub(REPO, REVISION)}/bulk_download.py",
                ),
            ),
            coverage="Nine configurations, eight with a train and a val split (ObjectBackfill: train only; the card: "
            "'not used to train any of our shared models', and the MolmoSpaces clone has no generator config "
            "for it); about 8.7 TB of train shards. Packages per split (train/val): "
            + "; ".join(f"{c} {t:,}/{v:,}" for c, (t, _, v, _) in CONFIGS.items())
            + ". The paper's Table 3 counts 1.7M episodes and 5,704 h over eight tasks; it names no configuration "
            "and no dataset revision. A collection opens the shards present locally (a partial mirror is marked "
            "partial). Episode lengths come from each part's valid_trajectory_index.json package, which is in the "
            "part's last shard; when that shard is not local (a download narrowed by include usually lacks it) or "
            "the part has none, opening reads every local package's HDF5 files. Unprocessed parts, without that "
            "index, valid_traj_mask, stats or video names, so their cameras cannot be read: "
            + UNPROCESSED
            + ". Converting to BRCD is the fast path for training.",
            omissions=(
                "Trajectories that valid_traj_mask marks invalid are not episodes; files without valid_traj_mask "
                "(the unprocessed parts) are read whole, their episodes' valid is null, as the publisher's "
                "stream_access_example.py treats them.",
                "Depth videos (H.264 gbrp) are not read; the publisher does not state their encoding.",
                "Cameras of the unprocessed parts are streams that raise when read: their files name no videos.",
                "obs_scene.frozen_config (a base64 pickle) is never unpickled; its text stays in episode metadata.",
                "The *.h5.bak copies inside house packages are not read.",
                "Non-episode packages are not read: <config>_aggregated_stats.json (per part), <config>_cache "
                "(DoorOpening val: a pickled training-code index) and FrankaPickAndPlaceOmniCamConfig_Untitled "
                "(train part 1: one 11-byte file). Per-trajectory stats/ are episode metadata.",
                "The shards/ directories and arrow_table.json of DoorOpening, RBY1Pick and RBY1PickAndPlace are an "
                "earlier unsplit layout (most shards byte-identical to train_shards, parts numbered differently); "
                "<split>_arrow_table.json duplicates the parquet index. Neither is mirrored or read.",
                "commercial_episodes.parquet (packages whose objects all have commercial-use licences) is reference "
                "only: its episode ordinals are not defined against trajectories, and packages without a row are "
                "not described.",
                "A package larger than 1 GiB decompressed (some RBY1Open train part 0 houses are 16 GB) cannot be "
                "read from shards; extract it and open the extracted split.",
            ),
        ),
    ),
    capture="scripted",
)
