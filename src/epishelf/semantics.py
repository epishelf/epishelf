"""Typed action descriptions; controller commands are not interchangeable vectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from .core import DataError

if TYPE_CHECKING:
    import numpy.typing as npt

    from ._typing import JSON


@dataclass(frozen=True)
class ActionComponent:
    name: str
    start: int
    stop: int
    mode: str
    units: str | None
    frame: str | None
    representation: str
    subject: str = "robot"


@dataclass(frozen=True)
class ActionSpec:
    components: tuple[ActionComponent, ...]
    controller: str | None
    control_rate_hz: float | None
    observation_timing: str | None
    evidence: tuple[str, ...]
    schema: str = "epishelf/action@1"

    def validate(self, value: npt.ArrayLike) -> None:
        value = np.asarray(value)
        if not self.components or value.shape != (max(c.stop for c in self.components),):
            raise DataError("Action shape disagrees with semantic profile")
        if value.dtype.kind not in "fiu" or not np.all(np.isfinite(value)):
            raise DataError("Action profile requires finite numeric values")
        occupied = set()
        for component in self.components:
            indices = set(range(component.start, component.stop))
            if component.start < 0 or not indices or occupied & indices:
                raise DataError("Action component ranges are invalid or overlapping")
            occupied.update(indices)


CALVIN_EVIDENCE = (
    "https://github.com/mees/calvin_env/blob/1431a46bd36bde5903fb6345e68b5ccc30def666/calvin_env/datarenderer.py",
    "https://github.com/mees/calvin_env/blob/1431a46bd36bde5903fb6345e68b5ccc30def666/calvin_env/utils/utils.py",
    "https://github.com/mees/calvin_env/blob/1431a46bd36bde5903fb6345e68b5ccc30def666/calvin_env/robot/robot.py",
)


def calvin_action_spec(key: str) -> ActionSpec:
    relative = key == "rel_actions"
    return ActionSpec(
        (
            ActionComponent(
                "tcp_position",
                0,
                3,
                "clipped_normalized_delta_from_observed_tcp" if relative else "absolute_target",
                "1" if relative else "m",
                "world",
                "xyz",
            ),
            ActionComponent(
                "tcp_orientation",
                3,
                6,
                "clipped_normalized_wrapped_euler_difference" if relative else "absolute_target",
                "1" if relative else "rad",
                "world",
                "euler_xyz",
            ),
            ActionComponent("gripper", 6, 7, "binary_open_close", "1", None, "+1 open; -1 close"),
        ),
        "CALVIN inverse-kinematics targets; relative execution depends on use_target_pose",
        None,
        None,
        CALVIN_EVIDENCE,
    )


def check_calvin_action_pair(
    absolute: npt.ArrayLike, relative: npt.ArrayLike, robot_obs: npt.ArrayLike, *, atol: float = 1e-6
) -> dict[str, float | int | str]:
    """Check the official renderer's clipped label derivation, not an inverse."""
    absolute, relative, robot_obs = (np.asarray(value, dtype=np.float64) for value in (absolute, relative, robot_obs))
    calvin_action_spec("actions").validate(absolute)
    calvin_action_spec("rel_actions").validate(relative)
    if robot_obs.ndim != 1 or len(robot_obs) < 6:
        raise DataError("CALVIN action derivation requires TCP position and Euler state")
    delta = absolute[:6] - robot_obs[:6]
    delta[3:6] = (delta[3:6] + np.pi) % (2 * np.pi) - np.pi
    scale = np.asarray([0.02] * 3 + [0.05] * 3)
    expected = np.r_[np.clip(delta / scale, -1, 1), absolute[-1]]
    if not np.allclose(relative, expected, rtol=0, atol=atol):
        raise DataError("CALVIN relative actions disagree with the official 0.02m/0.05rad clipped derivation")
    if absolute[-1] not in {-1, 1}:
        raise DataError("CALVIN gripper must be -1 (closed) or +1 (open)")
    return {
        "max_error": float(np.max(np.abs(relative - expected))),
        "clipped_dimensions": int(np.count_nonzero(np.abs(delta) > scale)),
        "inverse": "not lossless: source clipping remains",
    }


CALVIN_OFFICIAL = "calvin/official@1"
MANISKILL_PICKCUBE = "maniskill/pickcube-motionplanning@1"
_MANISKILL = "https://github.com/haosulab/ManiSkill/blob/652ad9353c0223507a938f0e8d990dd6f1c771ad"


def check_maniskill_sidecar(sidecar: Mapping[str, JSON] | None) -> None:
    """The pinned ManiSkill PickCube profile applies only to recordings of that commit, task and controller."""
    if (
        not sidecar
        or sidecar.get("commit_info", {}).get("commit_id") != "652ad9353c0223507a938f0e8d990dd6f1c771ad"
        or sidecar.get("env_info", {}).get("env_id") != "PickCube-v1"
        or sidecar["env_info"].get("env_kwargs", {}).get("control_mode") != "pd_joint_pos"
    ):
        raise DataError("ManiSkill semantic profile does not match source sidecar identity/controller")


def maniskill_field(name: str, shape: Sequence[int], action_length: int) -> tuple[str, str, dict[str, JSON]]:
    """(kind, clock, semantics) of a field of a pinned ManiSkill PickCube trajectory: states and observations have
    one entry more than actions and outcomes (state i before action i)."""
    if name.startswith(("env_states/", "obs/")) or name == "obs":
        expected = action_length + 1
        timing = "state/observation i before action i; terminal index T has no outgoing action"
        kind = "privileged_state" if name.startswith("env_states/") else "observation"
    elif name in {"actions", "success", "fail", "terminated", "truncated", "rewards"}:
        expected = action_length
        timing = "outgoing command i" if name == "actions" else "outcome of action i"
        kind = "action" if name == "actions" else name.removesuffix("s") if name == "rewards" else name
    else:
        raise DataError(f"Unmapped field in pinned ManiSkill profile: {name}")
    if shape[0] != expected:
        raise DataError(f"{name}: expected {expected} source transitions/states, found {shape[0]}")
    semantics: dict[str, JSON] = {
        "timing": timing,
        "alignment": "source transition index",
        "evidence": f"{_MANISKILL}/mani_skill/utils/wrappers/record.py",
    }
    if name == "actions":
        if tuple(shape[1:]) != (8,):
            raise DataError("Pinned Panda pd_joint_pos action must contain eight components")
        semantics["action"] = asdict(
            ActionSpec(
                (
                    ActionComponent(
                        "arm_joints", 0, 7, "absolute_joint_position", "rad", "joint", "panda_joint1..panda_joint7"
                    ),
                    ActionComponent(
                        "gripper",
                        7,
                        8,
                        "normalized_mimic_joint_target",
                        "1",
                        "joint",
                        "controller normalized command, not binary width",
                    ),
                ),
                "Panda pd_joint_pos",
                None,
                "env_states[i] before action[i]",
                (f"{_MANISKILL}/mani_skill/agents/robots/panda/panda.py",),
            )
        )
    return kind, "episode/frame", semantics
