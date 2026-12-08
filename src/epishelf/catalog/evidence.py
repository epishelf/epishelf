"""Sampled evidence per release (`Release.checks`): which samples were read or compared, and where the record is.

A release without checks is reader scope only. Reports are in reports/; the scripts that wrote them are named in
reports/README.md. Checks cover their samples, never the whole release.
"""

from .model import Check

_VLACT = "reports/vlact-sources.json"
_MOLMOACT2 = "reports/molmoact2-sources.json"
_REAL = "reports/real-and-plus-sources.json"
_PROFILES = "reports/profile-regression.json"
_HUMANOID = "reports/humanoid-umi-ego-sources.json"
_MOLMOACT2_EXPORT = Check(
    "One or two episodes prepared and read; numeric values equal the source Parquet. language_annotations/ is not read.",
    _MOLMOACT2,
)

_BRCD = "reports/brcd-releases.json"
_FRAMES = Check(
    "Every frame of both cameras of every episode of the four suites decoded (546,930 camera frames, the excluded "
    "episode included): only goal episode 82's wrist-camera steps 104-105 fail, so that episode is excluded.",
    "reports/libero-frames.json",
)

CHECKS = {
    "libero/epishelf": (
        _FRAMES,
        Check(
            "Each suite's conversion read back against ipec-no-noops (first, middle and last step of every stream of "
            "every episode; the receipt in the repository). 100 random training windows of `10` equal to "
            "ipec-no-noops'; whole download and a selected-episode download (`goal` 0:2) from the Hub, read and "
            "compared with the whole dataset. Read throughput and download time against ipec-no-noops.",
            _BRCD,
        ),
    ),
    "robotwin2/epishelf": (
        Check(
            "The conversion read back against starvla-clean (first, middle and last step of every stream of every "
            "episode); 100 random training windows equal to starvla-clean's; whole download and episodes "
            "1200-1202 downloaded from the Hub, read and compared. Read throughput and download time against "
            "starvla-clean.",
            _BRCD,
        ),
    ),
    "robodojo/epishelf": (
        Check(
            "The conversion read back against official-joint-v21 (first, middle and last step of every stream of every "
            "episode); 100 random training windows equal to official-joint-v21's. Read throughput and download time "
            "against official-joint-v21.",
            _BRCD,
        ),
    ),
    "robomme/epishelf": (
        Check(
            "The conversion read back against official-lerobot: values, records and texts equal at the first, middle "
            "and last step of every stream of every episode; H.264 frames' lowest PSNR 29.6 dB (front) and 27.1 dB "
            "(wrist), recorded in the repository's epishelf-conversion.json.",
        ),
    ),
    "molmobot/allenai": (
        Check(
            "The 2-4 smallest houses of four val splits and 2 of each of RBY1Pick train parts 0 and 2 downloaded "
            "with include (the unpacker against the Hub: whole-shard and partial range requests) and compared with an "
            "independent read (range reads, the zstd tool, tarfile, h5py, PyAV): unpacked files byte for byte, the "
            "episode set and lengths against each part's trajectory index and valid_traj_mask, every HDF5 value and "
            "JSON key with its absence, the task record, frame counts and first/middle/last frames of 78 RGB "
            "videos (18 episodes, 2,513 steps). FrankaPickOmniCamConfig/val downloaded whole and "
            "converted with copy (all 55,978 copied frames equal the source's) and with H.264. Other "
            "packages are unchecked.",
            "reports/molmobot-sources.json",
            (
                "FrankaPickOmniCamConfig/val",
                "FrankaPickAndPlaceOmniCamConfig/val",
                "FrankaPickAndPlaceNextToOmniCamConfig/val",
                "DoorOpeningDataGenConfig/val",
                "RBY1PickDataGenConfig/train",
            ),
        ),
    ),
    "robochallenge/table30": (
        Check(
            "Episode 0 from each of six UR5 repositories converted to BRCD with copy encoding; every numeric "
            "value, metadata and annotation equal on reopen, episode boundaries checked, MP4 bytes/PTS unchanged "
            "and first/middle/last decoded frames equal.",
            "reports/robochallenge-sources.json",
        ),
    ),
    "robochallenge/table30v2": (
        Check(
            "Episode 0 from each of three UR5 repositories converted to BRCD with copy encoding; every numeric "
            "value, metadata and annotation equal on reopen, episode boundaries checked, MP4 bytes/PTS unchanged "
            "and first/middle/last decoded frames equal.",
            "reports/robochallenge-sources.json",
        ),
    ),
    "libero/nvidia": (
        Check(
            "Selected streams of episodes 0 and 1 of every suite read; the suites stay distinct.",
            "reports/local-smoke.json",
        ),
        Check(
            "Every video packet of Spatial, Object, Goal and 10 decodes except Goal episode 82's wrist camera (step "
            "105), which the release excludes; `90` was not scanned.",
            "reports/libero-nvidia-video-scan.json",
            ("spatial", "object", "goal", "10"),
        ),
    ),
    "libero/ipec-no-noops": (
        _FRAMES,
        Check(
            "Episode 0 prepared under 64 MiB; an action element read and stream keys enumerated. Values of other "
            "suites and source-frame equivalence are unchecked.",
            None,
            ("spatial",),
        ),
    ),
    "libero/molmoact2": (_MOLMOACT2_EXPORT,),
    "libero-plus/official": (
        Check("Episode 0 prepared (4.4 MB); all declared streams read and numeric values equal the source.", _REAL),
    ),
    "libero-plus/lerobot": (
        Check("Episode 0 prepared (488.8 MB); all declared streams read and numeric values equal the source.", _REAL),
    ),
    "calvin/official": (
        Check(
            "One complete 1,675-frame debug validation recording prepared; every action/state triple matches the "
            "official derivation.",
            "reports/calvin-complete-recording.json",
            ("debug/validation",),
        ),
    ),
    "robotwin2/official": (
        Check(
            "`adjust_bottle` and `dump_bin_bigbin` sampled, the latter on five embodiments.",
            "reports/robotwin-task-selectors.json",
        ),
        Check(
            "All 510 archive paths of the pinned revision (50 tasks) parse into task, config, embodiment and split."
        ),
    ),
    "robotwin2/starvla-clean": (
        Check(
            "All 50 `adjust_bottle` episodes mapped onto the 50 native episodes of the pinned archive: a permutation, "
            "one native step fewer each; `action[t]` is the native vector at `t + 1`.",
            _VLACT,
            ("adjust_bottle",),
        ),
        Check(
            "Every task against the authors' clean aloha-agilex archive: all 2,500 episodes pair one to one with the "
            "2,500 native ones by joint vectors (native float64 rounded to float32); `observation.state[t]` is the native "
            "vector at `t` and `action[t]` at `t + 1`, one native step fewer per episode (549,787 of 552,287 steps); each instruction is one of the "
            "native episode's. Frames are 480x640 against the archives' 240x320: reduced to that size, 900 sampled "
            "frames differ by at most 3.0 of 255 on average.",
            "reports/robotwin-starvla-clean.json",
        ),
    ),
    "robotwin2/starvla-all": (
        Check("`randomized/turn_switch` episodes 0 and 499 read.", _VLACT, ("randomized/turn_switch",)),
    ),
    "domino/official": (
        Check(
            "Native `adjust_bottle` aloha-agilex clean level-1 episodes 0 and 49 and ARX-X5 randomized level-3 "
            "episode 0 range-read; joint vectors equal h5py.",
            _VLACT,
        ),
    ),
    "robodojo/official-joint-v21": (
        Check(
            "Episodes 0, 1, 100 and 3,499 prepared within byte budgets and read (cameras, values against the source "
            "Parquet, task records, 30-step windows); `action[t] = state[t+1]`, and episode 0's cameras align with its "
            "native HDF5 trajectory.",
            "reports/robodojo-prepared.json",
        ),
    ),
    "robodojo/official-joint-v30": (
        Check(
            "Episodes 0 and 1 prepared and read. Against the native HDF5 trajectory of episode 0, two of three "
            "cameras run one frame ahead of the state for most of the episode; against official-joint-v21, one camera "
            "of episode 1 does.",
            "reports/robodojo-prepared.json",
        ),
    ),
    "robodojo/official-ee": (
        Check(
            "Episodes 0 and 1 prepared and read; episode 0's cameras align with its native HDF5 trajectory, while one "
            "camera of episode 1 runs one frame ahead against official-joint-v21.",
            "reports/robodojo-prepared.json",
        ),
    ),
    "robocasa/davian-h50": (Check("RGB and numeric reads sampled.", _PROFILES),),
    "robocasa/davian-mg3000": (
        Check(
            "Shard metadata is inconsistent; `repair_shard_index=True` validates a unique repair instead of changing "
            "it silently.",
            "reports/robocasa-repair-smoke.json",
        ),
    ),
    "robocasa365/ember": (
        Check("RGB and numeric streams of episodes 0 and 1 read in all six subsets.", "reports/local-smoke.json"),
    ),
    "robocasa-gr1/nvidia": (
        Check(
            "Two of 24 tasks (three episodes) prepared and read; v2.0 `object` features read as float64 with the "
            "source modality layout.",
            _VLACT,
        ),
    ),
    "vla-arena/official-openpi": (
        Check(
            "L0 Large episodes 0 and 3,017 and Small episode 0 prepared and read; translation actions take only "
            "-1/0/1 in the samples.",
            _VLACT,
            ("l0-l", "l0-s"),
        ),
    ),
    "behavior/official-2026": (Check("Selected RGB, depth and numeric streams read.", _PROFILES),),
    "robocerebra/official": (
        Check("Coffee-table and kitchen-table HDF5 cases read.", "reports/preparation-lifecycle.json"),
    ),
    "maniskill/official": (
        Check("The PickCube state/action profile checked: Panda controller, T/T+1 alignment.", _PROFILES),
    ),
    "rlbench/daixianjie": (Check("One episode read.", "reports/remaining-smoke.json"),),
    "pusht/lerobot": (
        Check("Selected image and numeric streams read; bounded offline reopen.", "reports/pusht-prepared.json"),
    ),
    "abc130k/lerobot": (
        Check(
            "Episode 0 of each split, all streams at first/middle/last positions; three 224px cameras and numeric "
            "values checked; structured language columns stay native lists.",
            _REAL,
        ),
    ),
    "droid/cadene-1.0.0": (
        Check("Episode 0 prepared in 13.8 MB; all declared streams read and numeric values equal the source.", _REAL),
        Check(
            "Episodes 0, 1, 23,058, 46,116, 69,174 and 92,232 against the same RLDS 1.0.0 records (GCS, range-read): "
            "equal lengths; observation.state is the cartesian position, 0 and the gripper position, action the "
            "commanded cartesian velocity and 1 - the commanded gripper position, exactly; instructions equal. Each "
            "camera matches one RLDS camera at 34.0-38.5 dB (other pairings 6.7-11.6 dB): the wrist camera always, "
            "the exterior cameras swapped in five of the six.",
            "reports/droid-rlds.json",
        ),
    ),
    "droid/cadene-1.0.1": (
        Check(
            "Episodes 0 and 95,599 (past a 100,000-file repository listing) prepared and read; every non-video feature "
            "equals the source Parquet. 8-D state/action are joint position plus gripper; `date` and "
            "`task_category` repeat other fields.",
            _VLACT,
        ),
    ),
    "droid/lerobot-1.0.1": (
        Check(
            "Episode 0 prepared and read; every non-video feature equals the source Parquet and agrees with cadene-1.0.1.",
            _VLACT,
        ),
    ),
    "droid/robointer": (
        Check(
            "Episodes 0 and 152,985 extracted from their chunk tars and read; every non-video feature equals the "
            "source Parquet; `primary` is a per-episode exterior camera choice.",
            _VLACT,
        ),
    ),
    "droid/molmoact2": (_MOLMOACT2_EXPORT,),
    "molmoact/allenai": (
        Check("Household episode 0 and tabletop episode 1,965 prepared and read; values equal the source.", _VLACT),
    ),
    "molmoact/molmoact2": (_MOLMOACT2_EXPORT,),
    "bimanual-yam/molmoact2": (_MOLMOACT2_EXPORT,),
    "oxe/molmoact2": (_MOLMOACT2_EXPORT,),
    "so100/molmoact2": (Check("Four repositories prepared and read.", _MOLMOACT2),),
    "interndata-a1/griffinlabs": (
        Check(
            "Two split_aloha tasks, episode 0 each, prepared and read; `actions.*_joint.position[t]` equals the next "
            "state.",
            _VLACT,
        ),
    ),
    "unifolm-wbt/unitree": (
        Check(
            "Five repositories (Brainco, Inspire, Dex1 and both older-layout kinds), episode 0 each, prepared and read: "
            "every non-video feature equals the source Parquet; no action feature follows its state at t or t + 1 (at "
            "most 26 of 1,051 steps equal); "
            "the wrist IR frames read are black, with observation.infrared_valid 0 at every step.",
            _HUMANOID,
            (
                "G1_WBT_Brainco_Adjust_Sickbed",
                "G1_WBT_Inspire_Sort_Fruit",
                "G1_WBT_Dex1_Put_Clothes_into_Washing_Machine",
                "G1_WBT_Inspire_Take_Plates_Into_Dishwasher",
                "G1_WBT_Inspire_Pickup_Pillow_MainCamOnly",
            ),
        ),
    ),
    "hiw-500/bitrobot-lerobot": (
        Check(
            "Episodes 0 and 23,742 prepared and read; every non-video feature equals the source Parquet. Episode "
            "17,776 against its MCAP recording: one row per head image, which came at 16 Hz there, with timestamps "
            "1/30 s apart (28.3 s become 15.2 s); state, action and observation.state.wbc equal the logged messages "
            "and 44 of 46 sampled head frames are closest to the image of the same rank.",
            _HUMANOID,
        ),
    ),
    "hifi-umi-2k/simpleai": (
        Check(
            "Episode 0 of chunk-0397 (the smallest folder, 20 GB) prepared and read: every non-video feature equals "
            "the source Parquet; action[t] equals observation.state[t + 1] at every step and the last action the "
            "last state.",
            _HUMANOID,
            ("chunk-0397",),
        ),
    ),
    "robocoin/official-agilex": (
        Check(
            "Two repositories (three episodes) prepared and read: `action` equals `observation.state` in "
            "Cobot_Magic_clean_blackboard but the next state in Agilex_Cobot_Magic_fold_towel.",
            _VLACT,
        ),
    ),
    "agibot/official-2026": (
        Check(
            "One complete RichInteraction recording prepared from a 325.9 MB archive; all streams read, six RGB "
            "cameras and native uint16 depth checked.",
            _REAL,
        ),
    ),
    "cortex/official": (
        Check(
            "AgiBot Beta: labels and three cameras prepared for one task episode with the official sorted-ID mapping; "
            "not authenticated as Cortex's unpublished conversion.",
            "reports/cortex-beta-prepared.json",
            ("agibot/train",),
        ),
        Check(
            "Galaxea: one archive-backed labels/cameras episode prepared and read.",
            "reports/cortex-galaxea-prepared.json",
            ("galaxea/train",),
        ),
        Check(
            "BEHAVIOR: one episode's labels and three RGB cameras read from the exact public 2025 export; label "
            "interval inconsistencies remain.",
            "reports/cortex-behavior-smoke.json",
            ("behavior/train",),
        ),
        Check(
            "RoboTwin: the authors' ten-episode converted demo read; the native first episode has 171 frames against "
            "a 170-frame label, so strict raw alignment fails.",
            "reports/cortex-robotwin-demo-smoke.json",
            ("robotwin/train",),
        ),
    ),
}
