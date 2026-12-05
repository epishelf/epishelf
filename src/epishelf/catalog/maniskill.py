from ..semantics import MANISKILL_PICKCUBE
from ._papers import hub
from .model import Family, Release, Source

_MANISKILL = "demos/PickCube-v1/motionplanning/trajectory"
FAMILY = Family(
    "maniskill",
    "benchmark",
    "ManiSkill",
    "sim",
    "PickCube motion-planning state/action export",
    (
        Release(
            "official",
            "hdf5",
            "Official raw state/action trajectories. Camera observations need a separate simulator replay.",
            hub("haosulab/ManiSkill_Demonstrations", "d674485bbffdd533914e52d272fdda34c0515608"),
            {
                "pickcube-motionplanning": Source(
                    "hdf5",
                    "haosulab/ManiSkill_Demonstrations",
                    "d674485bbffdd533914e52d272fdda34c0515608",
                    f"{_MANISKILL}.h5",
                    companions=(f"{_MANISKILL}.json",),
                    options={"profile": MANISKILL_PICKCUBE},
                )
            },
            coverage="PickCube-v1 motion-planning demonstrations only.",
        ),
    ),
    capture="scripted",
)
