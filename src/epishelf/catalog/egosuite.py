from .model import Family, Release

FAMILY = Family(
    "egosuite",
    "corpus",
    "EgoSuite-Open100K",
    "real",
    "Egocentric recordings of people in MCAP; reference-only, with a conversion script",
    (
        Release(
            "lightwheel-egostandard",
            "mcap",
            "EgoStandard as Lightwheel publishes it in a gated Hub bucket: one MCAP file per episode with protobuf "
            "messages, the two head cameras as H.264 packets, camera and hand poses, body poses in the body sub-SKU, "
            "bad-frame flags and semantic segments.",
            "https://huggingface.co/datasets/LightwheelAI/EgoStandard",
            coverage="No MCAP reader here; examples/convert/egosuite.py shows a conversion of a local copy to BRCD.",
        ),
    ),
    capture="ego",
)
