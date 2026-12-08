from ._papers import LEROBOT, MOLMOACT2_NOTE, MOLMOACT2_OMISSION, STARVLA, hub
from ._papers import molmoact2_export as _molmoact2_export
from .model import Family, Release, ReportedResult, Source, Transformation

_NVIDIA = "nvidia/LIBERO_LeRobot_v3"
_NVIDIA_REVISION = "e5907374380b8f96511957e6ba5582be52a1e179"
_NVIDIA_README = f"https://huggingface.co/datasets/{_NVIDIA}/blob/{_NVIDIA_REVISION}/README.md"
_GOAL_82 = (
    82,
    "wrist-camera AV1 packet at 502.65 s (step 105) is rejected by the dav1d decoder (invalid data; the demuxer reads "
    "it), so steps 104-105 of observation.images.wrist_image cannot be decoded: "
    f"https://huggingface.co/datasets/{_NVIDIA}/blob/{_NVIDIA_REVISION}/"
    "libero_goal/videos/observation.images.wrist_image/chunk-000/file-000.mp4",
)
_IPEC = {
    "spatial": "bf14d6258218d12c2e3c1a3b9922e163cdf6455d",
    "object": "15657dac2ad1c01b4e94bf54ab0493b46a8d63f9",
    "goal": "222cf888ed360fad0a5f983748c1cc40743d43e7",
    "10": "e1a223d30b896c1613f270a2bfc63d382b3de7e1",
}
_MOLMOACT2_DOC = "https://huggingface.co/datasets/allenai/MolmoAct2-LIBERO-Dataset"
_EPISHELF = ("epishelf/libero-brcd", "bc1f569520d2b5d447b9d460d741124be89245c1")
_IPEC_GOAL_82 = (
    82,
    "steps 104-105 of observation.images.wrist_image cannot be decoded (the dav1d decoder rejects an AV1 packet as "
    "invalid data), as in the NVIDIA export's goal episode 82: "
    "https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot/blob/"
    "222cf888ed360fad0a5f983748c1cc40743d43e7/videos/chunk-000/observation.images.wrist_image/episode_000082.mp4",
)

FAMILY = Family(
    "libero",
    "benchmark",
    "LIBERO",
    "sim",
    "Four-suite demonstrations in several conversions",
    (
        Release(
            "nvidia",
            "lerobot-v3.0",
            "NVIDIA's LeRobot v3.0 conversion of the LIBERO demonstrations, one folder per suite.",
            _NVIDIA_README,
            {
                suite: Source(
                    "lerobot",
                    _NVIDIA,
                    _NVIDIA_REVISION,
                    f"libero_{suite}",
                    exclusions=(_GOAL_82,) if suite == "goal" else (),
                )
                for suite in ("spatial", "object", "goal", "90", "10")
            },
            transforms=(Transformation("lerobot_v3_conversion", "unknown", evidence=_NVIDIA_README),),
            coverage="Published `90` subset has 73 task IDs; not the full LIBERO-90.",
            published_task_ids={"spatial": 10, "object": 10, "goal": 10, "90": 73, "10": 10},
            benchmark_task_counts={"spatial": 10, "object": 10, "goal": 10, "90": 90, "10": 10},
        ),
        Release(
            "ipec-no-noops",
            "lerobot-v2.1",
            "IPEC-COMMUNITY's no-op-filtered LeRobot v2.1 release, one repository per suite; the exact no-op predicate "
            "and source-frame correspondence are not verified.",
            f"{STARVLA}/examples/simBenchmarks/LIBERO/README.md",
            {
                suite: Source(
                    "lerobot",
                    f"IPEC-COMMUNITY/libero_{suite}_no_noops_1.0.0_lerobot",
                    revision,
                    exclusions=(_IPEC_GOAL_82,) if suite == "goal" else (),
                )
                for suite, revision in _IPEC.items()
            },
            transforms=(
                Transformation(
                    "remove_no_ops", "filtered", evidence=f"{STARVLA}/examples/simBenchmarks/LIBERO/README.md"
                ),
            ),
            coverage="Four published suites; no LIBERO-90.",
            published_task_ids={"spatial": 10, "object": 10, "goal": 10, "10": 10},
            benchmark_task_counts={"spatial": 10, "object": 10, "goal": 10, "10": 10},
            reports=(
                ReportedResult(
                    "starvla-libero-4in1",
                    "StarVLA LIBERO 4-in-1",
                    f"{STARVLA}/examples/simBenchmarks/LIBERO/README.md",
                    "IPEC-COMMUNITY no-op-filtered spatial/object/goal/10",
                    "source named; exact dataset revisions not reported",
                    "LIBERO four-suite evaluation; model and recipe in linked report",
                ),
            ),
        ),
        Release(
            "epishelf",
            "brcd",
            "Epishelf's BRCD conversion of ipec-no-noops, one dataset per suite: the same episodes, values and AV1 "
            "videos (copied byte for byte), eight files per suite in place of about 1,300.",
            hub(*_EPISHELF),
            {
                suite: Source(
                    "brcd",
                    *_EPISHELF,
                    suite,
                    exclusions=((82, f"the source's episode, its video copied: {_IPEC_GOAL_82[1]}"),)
                    if suite == "goal"
                    else (),
                )
                for suite in _IPEC
            },
            transforms=(
                Transformation(
                    "brcd_conversion",
                    "lossless",
                    "epishelf convert libero/ipec-no-noops/<suite> --encoding copy: every stream and record, videos "
                    "copied",
                    parent="libero/ipec-no-noops",
                    evidence=hub(*_EPISHELF, "README.md"),
                ),
            ),
            coverage="Four published suites; no LIBERO-90.",
            published_task_ids={"spatial": 10, "object": 10, "goal": 10, "10": 10},
            benchmark_task_counts={"spatial": 10, "object": 10, "goal": 10, "10": 10},
            derived_from="libero/ipec-no-noops",
        ),
        Release(
            "lerobot-video",
            "lerobot-v3.0",
            "LeRobot's four-suite, 40-task video release; video encoding is lossy and not source-equivalent to other "
            "exports.",
            f"{LEROBOT}/docs/source/libero.mdx",
            {"all": Source("lerobot", "lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")},
            transforms=(Transformation("video_reencode", "lossy", evidence=f"{LEROBOT}/docs/source/libero.mdx"),),
            coverage="Four standard suites, 40 source task IDs in one repository; suite membership is not mapped.",
            published_task_ids={"all": 40},
            benchmark_task_counts={"all": 40},
        ),
        Release(
            "huggingfacevla-images",
            "lerobot-v3.0",
            "HuggingFaceVLA's four-suite LeRobot v3.0 image release; source equivalence is declared by LeRobot, not "
            "checked here.",
            f"{LEROBOT}/docs/source/libero.mdx",
            {"all": Source("lerobot", "HuggingFaceVLA/libero", "86958911c0f959db2bbbdb107eb3e17c5f9c798e")},
            transforms=(
                Transformation("lerobot_v3_conversion", "unknown", evidence=f"{LEROBOT}/docs/source/libero.mdx"),
            ),
            coverage="Four standard suites in one repository; suite membership is not mapped.",
        ),
        Release(
            "molmoact2",
            "lerobot-v3.0",
            f"Spatial, Object, Goal and Long in one repository, images in Parquet. {MOLMOACT2_NOTE}",
            _MOLMOACT2_DOC,
            {"all": Source("lerobot", "allenai/MolmoAct2-LIBERO-Dataset", "fe3ead447f44c0ea950396360b304cc2fb6be8f8")},
            transforms=(_molmoact2_export(_MOLMOACT2_DOC),),
            coverage="Spatial, Object, Goal and Long in one repository, 1,693 episodes; suite membership is not a "
            "column.",
            omissions=(MOLMOACT2_OMISSION,),
        ),
        Release(
            "official",
            "hdf5",
            "The authors' robomimic-style HDF5 demonstrations.",
            "https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/README.md",
            coverage="Official HDF5 download; no reader mapping or bounded preparation here yet.",
        ),
    ),
    capture="teleop",
)
