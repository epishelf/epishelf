from ._papers import hub
from .model import Family, Release, Source, Transformation

_LEROBOT = ("Yinpei/robomme_data_lerobot", "1510653cccb4d9e5165fb3141c06d88053decc20")
_H5 = ("Yinpei/robomme_data_h5", "a5e4e25ffe8af34f64944f9533d06455ce5f8337")
_EPISHELF = ("epishelf/robomme-brcd", "5448c721a9b6da6564b94bf62bbfbdb3922ff126")
_BENCH = "https://github.com/RoboMME/robomme_benchmark/blob/18060a611d7bf6f19939eb068d957e7c845fcc69"
_FORMAT = f"{_BENCH}/doc/h5_data_format.md"
_RATE = (
    "One step is one control step at 20 Hz: the environments keep ManiSkill's default control_freq of 20 "
    "(https://github.com/YinpeiDai/ManiSkill/blob/07be6fbc66350ddca200abfb0a11b692f078f7fd/mani_skill/utils/structs/types.py; "
    f"no override in {_BENCH}/src/robomme/env_record_wrapper/episode_config_resolver.py) and the authors' replay applies "
    f"one recorded step per env.step ({_BENCH}/scripts/dataset_replay.py). The LeRobot export's info.json says fps 10 "
    "(timestamps 0.1 s apart) for the same steps."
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
            "Epishelf's BRCD conversion of official-lerobot: the same 1,600 episodes and values at the environments' "
            "20 Hz, frames encoded as H.264 (5.7 GB in place of 130 GB), the four subgoal texts as records over the "
            "steps they hold.",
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
            omissions=(_RATE,),
            derived_from=f"robomme/official-lerobot@{_LEROBOT[1]}",
        ),
        Release(
            "official-lerobot",
            "lerobot-v2.1",
            "The authors' LeRobot v2.1 export: two 256x256 cameras as PNG images in the Parquet files (no videos), "
            "8-D joint state and action, four per-step subgoal texts, is_demo and exec_start_idx. Its info.json says "
            "fps 10; the environments step at 20 Hz.",
            hub(*_LEROBOT),
            {"all": Source("lerobot", *_LEROBOT)},
            coverage="1,600 episodes, 768,897 steps, 16 tasks; 130 GB.",
            omissions=(
                _RATE,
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
