from ._papers import hub
from .model import Family, Release, Source, Transformation, Unpack

REPO, REVISION = "allenai/molmobot-data", "159a5aecaf2ba73855940ad325b477b27d85da73"
MOLMOSPACES = "https://github.com/allenai/molmospaces/blob/735138876887eb64650742631b8dda841dd264bf"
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
UNPROCESSED = {  # (config, split) -> parts without a trajectory index package (the publisher did not post-process them)
    ("FrankaPickAndPlaceNextToOmniCamConfig", "train"): (0, 1),
    ("FrankaPickAndPlaceNextToOmniCamConfig", "val"): (0,),
    ("RBY1OpenDataGenConfig", "val"): (0,),
    ("RBY1PickAndPlaceDataGenConfig", "val"): (0, 1),
    ("RBY1PickDataGenConfig", "val"): (0, 1),
}
UNPROCESSED_ONLY = {
    ("RBY1OpenDataGenConfig", "val"),
    ("RBY1PickAndPlaceDataGenConfig", "val"),
    ("RBY1PickDataGenConfig", "val"),
}


def _source(config: str, split: str) -> Source:
    """The split's shards and index on the Hub; unpacked into `<config>/part<N>/<split>/` beside the other split."""
    return Source(
        "molmobot",
        REPO,
        REVISION,
        f"{config}/{split}_shards",
        options={"split": split},
        companions=(f"{config}/{split}_pkgs-00000-of-00001.parquet",),
        unpack=Unpack("molmobot-shards", config),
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
            "Ai2's MolmoBot-Data, published as shard tars of zstd-compressed per-house packages; download unpacks them "
            "into the publisher's own layout (bulk_download.py's `<config>/part<N>/<split>/house_<N>/`) of HDF5 "
            "trajectory files (JSON-per-step actions and joint states, numeric observations, camera parameters, "
            "outcomes) and one H.264 video per trajectory and camera, Franka cameras 624x352 and RB-Y1 1024x576. "
            "JSON fields become one stream per move group or key; controller semantics stay native.",
            hub(REPO, REVISION),
            {
                f"{config}/{split}": _source(config, split)
                for config, counts in CONFIGS.items()
                for split, packages in (("train", counts[0]), ("val", counts[2]))
                if packages and (config, split) not in UNPROCESSED_ONLY
            },
            transforms=(
                Transformation(
                    "molmospaces_post_processing",
                    "lossless",
                    rule="adds valid_traj_mask and stats/ to each HDF5 file, video names to obs/sensor_data "
                    "(repair_video_paths.py), and valid_trajectory_index.json and aggregated_stats.json per part, "
                    "without modifying existing data; not applied to the unprocessed parts (omissions)",
                    evidence=f"{MOLMOSPACES}/docs/data_processing.md",
                ),
                Transformation(
                    "molmobot_packaging",
                    "lossless",
                    rule="each house directory of a part and split as one tar compressed with zstd, packed "
                    "contiguously into shard tars indexed by <split>_pkgs parquet (path, shard_id, offset, size, "
                    "inflated_size, part); download reverses it",
                    evidence=f"{hub(REPO, REVISION)}/bulk_download.py",
                ),
            ),
            coverage="Nine configurations, eight with a train and a val split (ObjectBackfill: train only; the card: "
            "'not used to train any of our shared models', and the MolmoSpaces clone has no generator config "
            "for it); about 8.7 TB of train shards. Packages per split (train/val): "
            + "; ".join(f"{c} {t:,}/{v:,}" for c, (t, _, v, _) in CONFIGS.items())
            + ". The paper's Table 3 counts 1.7M episodes and 5,704 h over eight tasks; it names no configuration "
            "and no dataset revision. A collection is one split of a configuration; both splits unpack into the "
            "configuration's directory. include selects house packages by `part<N>/<split>/house_<N>`; each "
            "selected part's trajectory index and statistics come with it, and a collection with some houses is "
            "marked partial.",
            omissions=(
                "Unprocessed parts are not downloaded: "
                + "; ".join(
                    f"{c} {s} part{'s' * (len(p) > 1)} {', '.join(map(str, p))}" for (c, s), p in UNPROCESSED.items()
                )
                + ". They have no trajectory index and their files no valid_traj_mask, stats or video names; the "
                "RBY1Pick, RBY1PickAndPlace and RBY1Open val splits consist only of them and have no collection.",
                "Trajectories that valid_traj_mask marks invalid are not episodes.",
                "Depth videos (H.264 gbrp) are not read; the publisher does not state their encoding.",
                "obs_scene.frozen_config (a base64 pickle) is never unpickled; its text stays in episode metadata.",
                "The *.h5.bak copies in house directories are unpacked but not read.",
                "aggregated_stats.json is unpacked but not read; per-trajectory stats/ are episode metadata. The "
                "<config>_cache package (DoorOpening val: a pickled training-code index) and "
                "FrankaPickAndPlaceOmniCamConfig_Untitled (train part 1: one 11-byte file) are not downloaded.",
                "The shards/ directories and arrow_table.json of DoorOpening, RBY1Pick and RBY1PickAndPlace are an "
                "earlier unsplit layout (most shards byte-identical to train_shards, parts numbered differently); "
                "<split>_arrow_table.json duplicates the parquet index. Neither is downloaded or read.",
                "commercial_episodes.parquet (packages whose objects all have commercial-use licences) is reference "
                "only: its episode ordinals are not defined against trajectories, and packages without a row are "
                "not described.",
            ),
        ),
    ),
    capture="scripted",
)
