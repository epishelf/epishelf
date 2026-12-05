from ._papers import ROBOCASA, STARVLA
from .model import Family, Release, ReportedResult, Source, Transformation

_ROBOCASA365 = {
    "pretrain-mg": "91e741f7b603d75cb17b3caae617a37927842b0c",
    "pretrain-atomic": "d5eac857ee9b07ff089e89c594c64493b8df6e41",
    "pretrain-composite": "4a5e4552f8823b8c92944e08bba1ff268c51bef9",
    "target-atomic": "ee95cbe19134b1762b2d50fba87f5406d4d59143",
    "target-composite-seen": "d431cfc244ecfa55865ea3bf8681efa0fd2e54b5",
    "target-composite-unseen": "33f25a67c1a3116477a6c06f20ef22db3c7797ae",
}
FAMILY = Family(
    "robocasa365",
    "benchmark",
    "RoboCasa365",
    "sim",
    "Pretraining and target-task exports",
    (
        Release(
            "ember",
            "lerobot-v3.0",
            "Six flat LeRobot v3.0 exports by EMBER Lab (Berkeley); task_index counts language phrasings, not "
            "RoboCasa task classes.",
            "https://huggingface.co/collections/ember-lab-berkeley/robocasa365",
            {
                name: Source("lerobot", f"ember-lab-berkeley/robocasa365-{name}", revision)
                for name, revision in _ROBOCASA365.items()
            },
            transforms=(
                Transformation(
                    "flat_lerobot_conversion",
                    "unknown",
                    evidence="https://huggingface.co/collections/ember-lab-berkeley/robocasa365",
                ),
            ),
            coverage="The official leaderboard trains on the human pretraining data only, which pretrain-atomic and "
            "pretrain-composite export; pretrain-mg and the target-* collections belong to the foundation-model "
            "benchmark (pretraining, per-split fine-tuning). target-composite-unseen holds tasks absent from every "
            "pretraining collection.",
            omissions=("Target composite exports have no declared per-frame subtask fields in meta/info.json.",),
        ),
        Release(
            "official",
            "lerobot",
            "Task-specific official pretrain and target bundles, downloaded by RoboCasa's own scripts.",
            f"{ROBOCASA}/docs/datasets/using_datasets.md",
            coverage="Acquisition exists upstream but not in this reader.",
            reports=(
                ReportedResult(
                    "starvla-robocasa365-target",
                    "StarVLA RoboCasa365 target-task results",
                    f"{STARVLA}/examples/simBenchmarks/Robocasa_365/README.md",
                    "Official target/human task bundles; target-50 and seen-34 runs differ",
                    "official bundle family named; exact data revision not reported",
                    "Target kitchens; see linked task-specific results and training configurations",
                ),
            ),
        ),
    ),
    capture="scripted",
)
