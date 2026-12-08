from ._papers import LEROBOT, VLACT, hub
from .model import Family, Release, Source, Transformation, Unpack

TASKS = (  # the 50 RoboTwin 2.0 benchmark tasks
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size", "click_alarmclock",
    "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block", "handover_mic", "hanging_mug", "lift_pot",
    "move_can_pot", "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad", "open_laptop",
    "open_microwave", "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket", "place_cans_plasticbox",
    "place_container_plate", "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad",
    "place_object_basket", "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe",
    "press_stapler", "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object", "shake_bottle",
    "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two", "stack_bowls_three", "stack_bowls_two",
    "stamp_seal", "turn_switch",
)  # fmt: skip

_ROBOTWIN = ("TianxingChen/RoboTwin2.0", "c15cc97be71e35244b6605d2d84c187f8565cc4d")
_STARVLA_CLEAN = ("StarVLA/RoboTwin-Clean", "070d3b86d7db06f924702a82725dba0f4d89a433")
_STARVLA_ALL = ("StarVLA/RoboTwin-Randomized", "188c8b372b8945621726a70f4a9399047a922009")
_EPISHELF = ("epishelf/robotwin2-brcd", "75eae07de7fbd9cd7dadecea94ccb0a387130d78")
_STARVLA_CONVERTER = Transformation(
    "starvla_lerobot_conversion",
    "lossy",
    rule="observation.state[t] = joint_action/vector[t]; action[t] = joint_action/vector[min(t + 1, last)]",
    evidence=f"{VLACT}/examples/Robotwin/convert_robotwin_random_to_lerobot_v21.py",
)

FAMILY = Family(
    "robotwin2",
    "benchmark",
    "RoboTwin 2.0",
    "sim",
    "Task/config demonstrations across robot embodiments; StarVLA's clean/randomized LeRobot exports",
    (
        Release(
            "official",
            "robotwin-native",
            "The authors' native data: per-episode HDF5 files and instructions, published as one ZIP per task and "
            "configuration (`<task>/<embodiment>_<clean|randomized>_<count>.zip`) and unpacked by `download` into "
            "`<task>/<configuration>/`. Source JPEGs decode to RGB; controller semantics stay native.",
            hub(*_ROBOTWIN),
            {"all": Source("robotwin-files", *_ROBOTWIN, "dataset", unpack=Unpack("zip-files", "dataset"))},
            coverage="Opens the task/configuration directories present locally; include= selects some, and a "
            "downloaded selection takes exactly one. The benchmark's fixed training set is the 50 clean aloha-agilex "
            "demonstrations per task (`*/aloha-agilex_clean_50`); the randomized archives and other embodiments are "
            "additional data.",
        ),
        Release(
            "lerobot-unified",
            "lerobot-v3.0",
            "LeRobot's unified v3.0 export; task_index counts language labels, not the 50 benchmark tasks.",
            f"{LEROBOT}/docs/source/robotwin.mdx",
            {"all": Source("lerobot", "lerobot/robotwin_unified", "1287871839fae2296bc27b88a5457c3e1eba8e1f")},
        ),
        Release(
            "starvla-clean",
            "lerobot-v2.1",
            "StarVLA's LeRobot v2.1 conversion of the 50 aloha-agilex clean demonstrations of each task: 15 fps, "
            "three 640x480 cameras, 14-D joint state; its converter takes action[t] from the next step's joint vector. "
            "The same 2,500 episodes as the authors' clean archives, one step shorter each.",
            hub(*_STARVLA_CLEAN),
            {task: Source("lerobot", *_STARVLA_CLEAN, task) for task in TASKS},
            transforms=(_STARVLA_CONVERTER,),
            coverage="50 tasks x 50 aloha-agilex clean demonstrations, one dataset per task: the benchmark's fixed "
            "training set. One instruction per episode, where the authors' archives hold several.",
        ),
        Release(
            "epishelf",
            "brcd",
            "Epishelf's BRCD conversion of starvla-clean: its 2,500 episodes in one dataset, values and videos (copied "
            "byte for byte) unchanged, ten files in place of 10,404; an episode's task is in its ID "
            "(StarVLA/RoboTwin-Clean::<task>@<revision>/<episode>).",
            hub(*_EPISHELF),
            {"all": Source("brcd", *_EPISHELF)},
            transforms=(
                Transformation(
                    "brcd_conversion",
                    "lossless",
                    "the union of starvla-clean's 50 tasks converted with epishelf, --encoding copy: every stream and "
                    "record, videos copied",
                    parent="robotwin2/starvla-clean",
                    evidence=hub(*_EPISHELF, "README.md"),
                ),
            ),
            coverage="50 tasks x 50 aloha-agilex clean demonstrations in one dataset: the benchmark's fixed training "
            "set, as in starvla-clean.",
            derived_from=f"robotwin2/starvla-clean@{_STARVLA_CLEAN[1]}",
        ),
        Release(
            "starvla-all",
            "lerobot-v2.1",
            "StarVLA's LeRobot v2.1 conversion of the aloha-agilex clean (50 per task) and domain-randomized (500 per "
            "task) demonstrations, 15 fps, three 640x480 cameras, 14-D joint state.",
            hub(*_STARVLA_ALL),
            {
                f"{split}/{task}": Source("lerobot", *_STARVLA_ALL, f"{split.capitalize()}/{task}")
                for split in ("clean", "randomized")
                for task in TASKS
            },
            transforms=(_STARVLA_CONVERTER,),
            coverage="clean/<task> mostly shares files with starvla-clean (10,251 of 10,404 blobs identical). "
            "randomized/<task> is outside the benchmark's fixed training set (clean demonstrations only).",
        ),
    ),
    capture="scripted",
)
