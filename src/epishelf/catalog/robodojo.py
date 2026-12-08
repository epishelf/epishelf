from __future__ import annotations

from ._papers import hub
from .model import Family, Release, ReportedResult, Source, Transformation

_REPO = ("RoboDojo-Benchmark/RoboDojo", "7289160159f99f9a65d3dc56921b053e14676326")
_EPISHELF = ("epishelf/robodojo-brcd", "6526c5d2535e6cedf4228ea9fc48d8bdd31f35a8")
_XPL = "https://github.com/XPolicyLab/XPolicyLab/blob/5b0674017b9c1525fd8a9d7c25f2b76cae64e945"
_HF = f"https://huggingface.co/datasets/{_REPO[0]}/tree/{_REPO[1]}/data"
_DOWNLOAD = (
    "https://github.com/RoboDojo-Benchmark/RoboDojo/blob/266130a3ec41ba9b20b0e5648d2f3542f219c06c/"
    "scripts/RoboDojo/download_data.sh"
)
_TASKS = {"all": 35}  # 34 training tasks and the domain-randomized `dlc` directory
_SCORED = {"all": 54}  # 42 tasks plus 12 random-layout variants
_FRAMES = (
    "The paper's Table 10 counts one frame more per episode (1,859,602) than this export and the HDF5 trajectories "
    "(1,856,102), whose files carry fix_obs_shift_rgb='shift_drop_first_drop_last+rgb_jpeg'; the change is not "
    "otherwise documented."
)
_SHIFT = (
    "Some camera streams are one frame ahead of the state for most of an episode, against the HDF5 trajectory and "
    "official-joint-v21 (sampled: see reports/robodojo-prepared.json); extent across the export unknown."
)
_EVAL_ONLY = (
    "No demonstrations for the 8 Open tasks or the 12 random-layout Generalization variants (evaluation only)."
)
_NO_HDF5_FIELDS = "End-effector poses, depth and camera parameters of the HDF5 trajectories are not in this export."
_JOINT = Transformation(
    "xpolicylab_lerobot_conversion",
    "lossy",
    rule="state and action: per arm 6 arm-joint values then 1 gripper (end-effector joint) value (arx_x5 arm_dim 6, "
    "ee_dim 1 in utils/robot/_robot_info.json); cameras AV1",
    evidence=f"{_XPL}/README.md#official-lerobot-conversion",
)
_BOARD = "Official RoboDojo cloud evaluation, 3 seeds"


def _report(
    rid: str, title: str, page: str, data: str, match: str, result: str | None, evaluation: str = _BOARD
) -> ReportedResult:
    return ReportedResult(
        rid, title, f"{_XPL}/policy/{page}/README.md#data-processing", data, match, evaluation, result
    )


def _lerobot(
    name: str,
    version: str,
    folder: str,
    note: str,
    transform: Transformation,
    coverage: str,
    omissions: tuple[str, ...],
    reports: tuple[ReportedResult, ...] = (),
) -> Release:
    return Release(
        name,
        f"lerobot-v{version}",
        note,
        _DOWNLOAD,
        {"all": Source("lerobot", *_REPO, f"data/{folder}")},
        transforms=(transform,),
        coverage=coverage,
        published_task_ids=_TASKS,
        benchmark_task_counts=_SCORED,
        omissions=(_EVAL_ONLY, _FRAMES, *omissions),
        reports=reports,
    )


FAMILY = Family(
    "robodojo",
    "benchmark",
    "RoboDojo",
    "sim",
    "Dual-arm joint and end-effector LeRobot exports, 35 task directories",
    (
        _lerobot(
            "official-joint-v30",
            "3.0",
            "RoboDojo_lerobot_v30_video",
            "Official LeRobot v3.0 export: 14-D joint and gripper state/action, three 640x480 AV1 cameras at 25 fps.",
            _JOINT,
            "3,500 episodes of 35 task directories in one repository folder; tasks are instruction texts.",
            (_SHIFT, _NO_HDF5_FIELDS),
            (
                _report(
                    "galaxea-g05-robodojo",
                    "GalaxeaVLA (G0.5), Galaxea AI",
                    "G05",
                    "RoboDojo LeRobot v3.0 joint export, read directly",
                    "export named; revision not reported",
                    "20.23 score / 14.88% success (leaderboard, checked 2026-10-05)",
                ),
                _report(
                    "dexmal-dm05-robodojo",
                    "DM0.5 (OpenDM adapter), Dexmal",
                    "OpenDM",
                    "Latest joint+gripper LeRobot v3.0 export from main, dlc excluded",
                    "export named; revision 'latest main', not pinned",
                    "24.90 score / 19.34% success (leaderboard, checked 2026-10-05)",
                ),
                _report(
                    "kinrt-robodojo",
                    "KinRT Full35, IIGroup",
                    "KinRT",
                    "RoboDojo_lerobot_v30_video, all 35 task directories",
                    "export named; revision not reported",
                    "13.02 score / 8.80% success (leaderboard, checked 2026-10-05)",
                ),
            ),
        ),
        _lerobot(
            "official-joint-v21",
            "2.1",
            "RoboDojo_lerobot_v21_video",
            "Official LeRobot v2.1 export, one file per episode: 14-D joint and gripper state/action, three 640x480 "
            "AV1 cameras at 25 fps; encoded separately from official-joint-v30.",
            _JOINT,
            "3,500 episodes, one data and three video files each; the same layout as official-joint-v30.",
            (_NO_HDF5_FIELDS,),
            (
                _report(
                    "aha-wam-robodojo",
                    "AHA-WAM, trained by the RoboDojo team",
                    "AHA_WAM",
                    "Prepared RoboDojo LeRobot v2.1 video dataset (RoboDojo_lerobot_v21_video)",
                    "export named; revision not reported",
                    "4.8 score (leaderboard, checked 2026-10-05)",
                ),
            ),
        ),
        Release(
            "epishelf",
            "brcd",
            "Epishelf's BRCD conversion of official-joint-v21: the same 3,500 episodes, values and AV1 videos (copied "
            "byte for byte), 39 files in place of 14,004.",
            hub(*_EPISHELF),
            {"all": Source("brcd", *_EPISHELF)},
            transforms=(
                Transformation(
                    "brcd_conversion",
                    "lossless",
                    "epishelf convert robodojo/official-joint-v21/all --encoding copy: every stream and record, videos "
                    "copied",
                    parent="robodojo/official-joint-v21",
                    evidence=hub(*_EPISHELF, "README.md"),
                ),
            ),
            coverage="3,500 episodes of 35 task directories, as in official-joint-v21.",
            published_task_ids=_TASKS,
            benchmark_task_counts=_SCORED,
            omissions=(_EVAL_ONLY, _FRAMES, _NO_HDF5_FIELDS),
            derived_from=f"robodojo/official-joint-v21@{_REPO[1]}",
        ),
        _lerobot(
            "official-ee",
            "3.0",
            "RoboDojo_ee_lerobot_v30_video",
            "LeRobot v3.0 end-effector export: 16-D pose and gripper state/action (frame unstated), three 640x480 "
            "AV1 cameras at 25 fps.",
            Transformation(
                "ee_lerobot_export",
                "unknown",
                rule="state and action: per arm the HDF5 ee_poses [x, y, z, qw, qx, qy, qz] then the gripper joint",
                evidence=_DOWNLOAD,
            ),
            "3,500 episodes of 35 task directories in one repository folder; tasks are instruction texts.",
            (
                _SHIFT,
                "Its converter is not published: XPolicyLab's official LeRobot converters are joint-space only.",
                "Pose frame (robot base or world), action timing and gripper units are not stated.",
            ),
        ),
        Release(
            "official-hdf5",
            "hdf5",
            "Native per-episode HDF5 trajectories (XPolicyLab trajectory format).",
            f"{_HF}/RoboDojo",
            coverage="35 task directories, 1.85 TB; no reader here.",
            reports=(
                _report(
                    "xiaomi-robotics-1-robodojo",
                    "Xiaomi-Robotics-1, Xiaomi",
                    "Xiaomi_Robotics_1",
                    "RoboDojo HDF5 episodes converted to relative end-effector actions (xr1 format)",
                    "source named; revision and task population not reported",
                    "20.07 score / 13.93% success (leaderboard, checked 2026-10-05)",
                ),
                _report(
                    "pi05-robodojo",
                    "pi0.5, trained by the RoboDojo team",
                    "Pi_05",
                    "RoboDojo demonstrations converted to LeRobot inside openpi's environment, official keys",
                    "source named; revision not reported",
                    "11.44 score / 6.93% success (leaderboard, checked 2026-10-05)",
                ),
            ),
        ),
        Release(
            "official-depth",
            "hdf5",
            "HDF5 trajectories with depth observations; the publisher removed them from the repository on 2026-12-01.",
            f"https://huggingface.co/datasets/{_REPO[0]}/commit/dd25f96dcaff15be721168c8a067c3a3589f09b4",
            coverage="Was 35 task directories, 4.11 TB; no longer published, and no reader here.",
        ),
        Release(
            "official-real",
            "hdf5",
            "Real-robot HDF5 trajectories on ARX X5, Piper X and Piper.",
            f"{_HF}/RoboDojo_real",
            coverage="18 task directories, 0.27 TB; no reader here.",
            capture="teleop",  # leader-follower arms; the simulated releases are mostly synthesized
            domain="real",
        ),
    ),
    capture="scripted",
)
