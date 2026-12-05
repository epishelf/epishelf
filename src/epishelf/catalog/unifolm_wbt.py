from .model import Family, Release, Source, manifest

MANIFEST = manifest("unifolm_wbt")

FAMILY = Family(
    "unifolm-wbt",
    "corpus",
    "UnifoLM-WBT",
    "real",
    "Unitree G1 whole-body teleoperation with dexterous hands, one repository per task",
    (
        Release(
            "unitree",
            "lerobot-v3.0",
            "Unitree's G1_WBT_* repositories, LeRobot v3.0 at 30 fps with AV1 video: head stereo and wrist cameras "
            "(480x640), joints of legs, waist and arms, both hands' finger values, end-effector poses in the base and "
            "torso frames, torso, head-camera and base poses and a base velocity command, each as its own feature "
            "under observation.state.* and action.*.",
            f"https://huggingface.co/collections/{MANIFEST['collection']}",
            {
                repo.split("/")[1]: Source("lerobot", repo, revision, MANIFEST["folders"].get(repo, ""))
                for repo, revision in MANIFEST["repos"].items()
            },
            coverage=f"{len(MANIFEST['repos'])} repositories, each pinned: the {len(MANIFEST['repos']) - len(MANIFEST['outside_collection'])} "
            f"that Unitree's UnifoLM-WBT collection lists and {len(MANIFEST['outside_collection'])} more `G1_WBT_*` "
            "repositories in an older layout (36-D joint vectors, 12-D end-effector vectors; three with two "
            "cameras, `cam_0` and `cam_1`, in a subfolder).",
            omissions=(
                "Finger channels differ by hand (Brainco and Inspire 6 per hand in different orders, Dex1 one); "
                "info.json does not name them, the repositories' README.md does.",
                "Which frame each pose's axes are in, and whether action[t] is a target for t or t + 1, are not "
                "stated.",
            ),
        ),
    ),
    capture="teleop",
)
