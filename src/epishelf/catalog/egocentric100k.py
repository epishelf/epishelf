from .model import Family, Release

_REPO = ("builddotai/Egocentric-100K", "fae604b751b25337d6fd8c4c53e595910c28f68f")

FAMILY = Family(
    "egocentric-100k",
    "corpus",
    "Egocentric-100K",
    "real",
    "Head-mounted fisheye video of factory work in WebDataset tars; reference-only",
    (
        Release(
            "builddotai",
            "webdataset",
            "Build AI's release in a gated repository: WebDataset tar shards per factory and worker, each clip an "
            "H.265 MP4 (456x256, 30 fps, about 3 minutes) with a JSON of its metadata, and the worker's fisheye "
            "intrinsics; video only, no poses or actions.",
            f"https://huggingface.co/datasets/{_REPO[0]}/blob/{_REPO[1]}/README.md",
            coverage="No WebDataset reader here.",
        ),
    ),
    capture="ego",
)
