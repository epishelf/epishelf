from ..semantics import CALVIN_OFFICIAL
from .model import Family, Release, Source

_CALVIN_ARCHIVES = {
    "debug": "calvin_debug_dataset",
    "d_d": "task_D_D",
    "abc_d": "task_ABC_D",
    "abcd_d": "task_ABCD_D",
}
FAMILY = Family(
    "calvin",
    "benchmark",
    "CALVIN",
    "sim",
    "D→D, ABC→D and ABCD→D recordings with language",
    (
        Release(
            "official",
            "calvin-npz",
            "Official NPZ recordings, prepared by bounded ZIP range reads. The language pickle is kept but never "
            "loaded without trust_pickle=True.",
            "https://github.com/mees/calvin",
            {
                f"{setting}/{partition}": Source(
                    "calvin",
                    f"http://calvin.cs.uni-freiburg.de/dataset/{archive}.zip",
                    None,
                    f"{archive}/{partition}",
                    options={"profile": CALVIN_OFFICIAL},
                )
                for setting, archive in _CALVIN_ARCHIVES.items()
                for partition in ("training", "validation")
            },
            coverage="Upstream HTTP has no authenticated checksum or revision; a local copy is identified by the "
            "ETag recorded when it was prepared.",
        ),
    ),
    capture="teleop",
)
