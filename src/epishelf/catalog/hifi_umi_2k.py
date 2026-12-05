from .model import Family, Release, ReportedResult, Source, manifest

MANIFEST = manifest("hifi_umi_2k")
_PAPER = "https://arxiv.org/html/2607.25895"

FAMILY = Family(
    "hifi-umi-2k",
    "corpus",
    "HiFi-UMI-2K",
    "real",
    "Handheld bimanual gripper recordings (UMI-style) with six cameras, in 398 LeRobot v3.0 folders",
    (
        Release(
            "simpleai",
            "lerobot-v3.0",
            "Simple AI's release: 398 LeRobot v3.0 folders (chunk-NNNN/part-0000) at 25 fps with H.264 video of six "
            "512x640 cameras (head stereo pair, two per hand); 20-D state and action (per hand, right first: "
            "position, 6D rotation, gripper angle) with per-dimension validity masks and a per-frame `valid.frame` "
            "flag; faces mosaicked.",
            f"https://huggingface.co/datasets/{MANIFEST['repo']}/blob/{MANIFEST['revision']}/README.md",
            {
                folder.split("/")[0]: Source("lerobot", MANIFEST["repo"], MANIFEST["revision"], folder)
                for folder in MANIFEST["datasets"]
            },
            coverage="398 folders: 482,060 episodes, 192,297,515 frames (2,137 h at 25 fps).",
            omissions=(
                "Frames with valid.frame false (black frames where a camera's frame was missing) are kept as "
                "published; selecting valid frames is the trainer's.",
                "Poses are in a world frame with an arbitrary origin per recording.",
            ),
            reports=(
                ReportedResult(
                    "hifi-umi-post-training",
                    "HiFi-UMI, Section 6.2: post-training on UMI data alone",
                    f"{_PAPER}#S6.SS2",
                    "3,200 HiFi-UMI trajectories per task from the source corpus; not said to be in HiFi-UMI-2K",
                    "Family",
                    "Four tabletop tasks on a bimanual Marvin M6 platform, 40 rollouts per task and policy",
                    "Success with UMI against teleoperation post-training: StarVLA-QwenPI 82/160 vs 86/160, "
                    "OpenPI-pi0.5 124/160 vs 119/160, LingBot-VA 91/160 vs 92/160",
                ),
                ReportedResult(
                    "hifi-umi-pre-training",
                    "HiFi-UMI, Section 6.3: pre-training on 4,000 hours",
                    f"{_PAPER}#S6.SS3",
                    "4,000 hours of the source corpus; its overlap with HiFi-UMI-2K is not stated",
                    "Family",
                    "Held-out and unseen-task action error; real-robot post-training success of StarVLA-QwenPI",
                    "Held-out action error 61% lower over one pass; unseen-task error 41% lower; post-training "
                    "success 18.1 points higher than from a randomly initialized action policy",
                ),
            ),
        ),
    ),
    capture="umi",
)
