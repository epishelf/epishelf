from .model import Family, Release, Source, Transformation

_RAW = ("BitRobot/HIW-500", "c35830b9fcccf444c0318560466d0e35c7285675")
_LEROBOT = ("BitRobot/HIW-500-LeRobot", "2d32431d3be3b0621c462759b02f7b378e53c2cc")

FAMILY = Family(
    "hiw-500",
    "corpus",
    "HIW-500 (Humanoids In-the-Wild)",
    "real",
    "Unitree G1 whole-body teleoperation in homes: ROS 2 MCAP recordings and their LeRobot conversion",
    (
        Release(
            "bitrobot",
            "mcap",
            "The recordings as BitRobot publishes them: per episode one ROS 2 MCAP file (CDR messages: JPEG images "
            "of the head and both wrist cameras with the wrists' two IR streams, joint state and command, Dex1 "
            "gripper state and command, IMU, odometry, the teleoperation's whole-body command, annotations), an "
            "info.json with task, scene and timed subtasks, and camera calibration.",
            f"https://huggingface.co/datasets/{_RAW[0]}/blob/{_RAW[1]}/README.md",
            coverage="No MCAP reader here; the LeRobot conversion (`bitrobot-lerobot`) is readable.",
        ),
        Release(
            "bitrobot-lerobot",
            "lerobot-v3.0",
            "BitRobot's LeRobot v3.0 conversion at 30 fps with AV1 video: the head camera as one 480x1280 stream and "
            "the two wrist cameras at 480x640; 29 joint positions; a 23-D whole-body command (base velocity, attitude "
            "and height, both end-effector poses, both controllers' trigger and squeeze) as action and as "
            "observation.state.wbc; per-frame language features.",
            f"https://huggingface.co/datasets/{_LEROBOT[0]}/blob/{_LEROBOT[1]}/README.md",
            {"all": Source("lerobot", *_LEROBOT)},
            transforms=(
                Transformation(
                    "mcap_to_lerobot_v3",
                    "unknown",
                    rule="the conversion is unpublished; the ten tasks of the MCAP release (91 fewer episodes in two "
                    "of them) plus 760 episodes of an eleventh task, building children table",
                    parent=f"hiw-500/bitrobot@{_RAW[1]}",
                    evidence=f"https://huggingface.co/datasets/{_LEROBOT[0]}/blob/{_LEROBOT[1]}/README.md",
                ),
            ),
            coverage="23,743 episodes, 40,839,947 frames (378 h at 30 fps), 11 tasks.",
            omissions=(
                "A row is a head image and timestamps are row / 30 s: an episode whose head camera ran slower plays "
                "faster than recorded (one of 16 Hz checked; reports/humanoid-umi-ego-sources.json).",
                "The wrist IR streams, odometry, IMU and calibration of the MCAP release are not in the conversion.",
                "Which raw episode each episode comes from is not recorded.",
            ),
        ),
    ),
    capture="teleop",
)
