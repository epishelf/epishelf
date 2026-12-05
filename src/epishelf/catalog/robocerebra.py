from ._papers import hub
from .model import Family, Release, Source

FAMILY = Family(
    "robocerebra",
    "benchmark",
    "RoboCerebra",
    "sim",
    "Native scene/case state and action recordings",
    (
        Release(
            "official",
            "hdf5",
            "The RoboCerebra training set: one HDF5 file per case. External video alignment is unknown.",
            hub("qiukingballball/RoboCerebra", "5d2e1e361bf65aabbe4d18179515f5a10936cc96"),
            {
                "all": Source(
                    "hdf5-files",
                    "qiukingballball/RoboCerebra",
                    "5d2e1e361bf65aabbe4d18179515f5a10936cc96",
                    "RoboCerebra_trainset",
                )
            },
            coverage="Opens the cases present locally; include= selects some.",
        ),
    ),
    capture="teleop",
)
