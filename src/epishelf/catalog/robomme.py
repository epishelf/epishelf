from ._papers import hub
from .model import Family, Release, Source, Transformation

_LEROBOT = ("Yinpei/robomme_data_lerobot", "1510653cccb4d9e5165fb3141c06d88053decc20")
_H5 = ("Yinpei/robomme_data_h5", "a5e4e25ffe8af34f64944f9533d06455ce5f8337")
_EPISHELF = ("epishelf/robomme-brcd", "d59f7cf2f59275f0f63b81c1a9c4f3e58afaacc5")
_FORMAT = (
    "https://github.com/RoboMME/robomme_benchmark/blob/18060a611d7bf6f19939eb068d957e7c845fcc69/doc/h5_data_format.md"
)

FAMILY = Family(
    "robomme",
    "benchmark",
    "RoboMME",
    "sim",
    "Memory-dependent Franka Panda manipulation, 16 tasks x 100 demonstrations",
    (
        Release(
            "epishelf",
            "brcd",
            "Epishelf's BRCD conversion of official-lerobot: the same 1,600 episodes and values, frames encoded as "
            "H.264 (5.7 GB in place of 130 GB), the four subgoal texts as records over the steps they hold.",
            hub(*_EPISHELF),
            {"all": Source("brcd", *_EPISHELF)},
            transforms=(
                Transformation(
                    "brcd_conversion",
                    "lossy",
                    "frames re-encoded as mp4/h264:crf=18:gop=10; values unchanged; each per-step subgoal column as "
                    "records, one per run of equal text",
                    parent="robomme/official-lerobot",
                    evidence=hub(*_EPISHELF, "README.md"),
                ),
            ),
            coverage="1,600 episodes, 768,897 steps, 16 tasks.",
            derived_from=f"robomme/official-lerobot@{_LEROBOT[1]}",
        ),
        Release(
            "official-lerobot",
            "lerobot-v2.1",
            "The authors' LeRobot v2.1 export: two 256x256 cameras as PNG images in the Parquet files (no videos), "
            "8-D joint state and action at 10 fps, four per-step subgoal texts, is_demo and exec_start_idx.",
            hub(*_LEROBOT),
            {"all": Source("lerobot", *_LEROBOT)},
            coverage="1,600 episodes, 768,897 steps, 16 tasks; 130 GB.",
            omissions=(
                "End-effector state and actions, waypoint actions, camera parameters, multiple-choice options and "
                f"depth are in the authors' HDF5 files only ({_FORMAT}).",
            ),
        ),
        Release(
            "official-h5",
            "hdf5",
            "The authors' HDF5 files, one per task, each tar.xz-compressed: one HDF5 group per step with every field "
            "(cameras, depth, joint and end-effector state and actions, subgoals). No reader: "
            "examples/convert/robomme_h5.py converts them.",
            hub(*_H5),
        ),
    ),
    capture="scripted",
)
