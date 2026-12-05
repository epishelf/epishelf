# UnifoLM-WBT

Corpus · real · [collection](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset-69a8fddf623895884e663d0f) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Unitree's whole-body teleoperation of a G1 humanoid with dexterous hands (Brainco or Inspire, six values a hand) or
Dex1 grippers, doing household tasks: one LeRobot v3.0 repository per task under
[unitreerobotics](https://huggingface.co/unitreerobotics), `G1_WBT_<hand>_<task>`, under Apache 2.0. Epishelf pins
every such repository ([manifest](../../src/epishelf/catalog/manifests/unifolm_wbt.json)): the 55 that Unitree's
UnifoLM-WBT collection lists and four more in an older layout.

## Start here

There is one release, `unitree`, with one collection per repository, named as the repository
(`G1_WBT_Brainco_Make_Bed`). Read the repository's README.md before using the hand values: the order of the six
finger channels differs between Brainco and Inspire hands. A v3.0 episode shares a 100 MB data file and up to 200 MB
of video per camera with its neighbours; one episode took 0.5 to 1 GB in the sampled repositories.

```python
import epishelf

release = epishelf.families["unifolm-wbt"].release("unitree")
name = "G1_WBT_Brainco_Make_Bed"
path = "data/unifolm-wbt"
release.download([name], local_dir=path, episodes=[0], max_bytes=2 * 1024**3)
dataset = release.load(name, path=path)
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `unitree` | lerobot-v3.0 | 59: `G1_WBT_Brainco_Adjust_Sickbed`, `G1_WBT_Brainco_Clean_Tea_Table_Garbage`, `G1_WBT_Brainco_Collect_Plates_Into_Dishwasher`, `G1_WBT_Brainco_Empty_Folder_In_Cabinet`, `G1_WBT_Brainco_Hang_Up_Clothes`, … | 59 repositories ([document](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset-69a8fddf623895884e663d0f)) | [sampled](#checks) | — |

- `unitree`: Unitree's G1_WBT_* repositories, LeRobot v3.0 at 30 fps with AV1 video: head stereo and wrist cameras (480x640), joints of legs, waist and arms, both hands' finger values, end-effector poses in the base and torso frames, torso, head-camera and base poses and a base velocity command, each as its own feature under observation.state.* and action.*.
<!-- /generated:releases -->

The 59 repositories hold 14,343 episodes and 15,014,476 frames (139.0 h at 30 fps), by their `meta/info.json`.

### The collection's layout (55 repositories)

Every camera is 480×640 AV1 at 30 fps: `observation.images.head_stereo_left`, `…head_stereo_right`, `…wrist_left`,
`…wrist_right`, and in 21 repositories the wrist IR cameras `…wrist_left_ir`, `…wrist_right_ir` with
`observation.infrared_valid` (`G1_WBT_Brainco_Pick_Up_Clothes` also has `…head_stereo_left_rec` and `…head_stereo_right_rec`). Each quantity is its
own feature; the repositories' README.md describes them:

| Quantity | `observation.state.*` | `action.*` |
| --- | --- | --- |
| Leg, waist and arm joints | `left_leg`, `right_leg` (6), `waist_state_joint` (3), `lower_body` (15: both legs and the waist), `left_arm`, `right_arm` (7) | `left_leg`, `right_leg`, `waist_action_joint`, `lower_body`, `left_arm`, `right_arm` |
| Hands | `hand_state` (12, or 2 for Dex1), `left_fig6d`, `right_fig6d` (6; `left_gripper`, `right_gripper` for Dex1) | `hand_cmd`, `left_fig6d`, `right_fig6d` (Dex1: grippers) |
| End effectors (x, y, z, roll, pitch, yaw) | `left_ee_pose_gripper_base`, `left_ee_pose_gripper_torso`, `right_ee_pose_gripper_base`, `right_ee_pose_gripper_torso`; `recomputed_ee_valid` (1), whether they were recomputed validly | the same four poses, no validity flag |
| Torso, head camera (D435), base | `state_torso` (6), `state_d435` (6), `state_base_pose` (7: x, y, z, qx, qy, qz, qw), `state_base_rot` (6: gravity and angular velocity), `state_base_rot_quat` (4) | `action_torso`, `action_d435`, `action_base_pose`, `action_base_rot` (4) |
| Base command | — | `base_command` (4: vx, vy, angle_z, height) |

`G1_WBT_Inspire_Put_Sink_Towel` lacks `state_base_rot`, `state_base_rot_quat` and `action_base_rot`.

### The older layout (4 repositories)

`G1_WBT_Inspire_Take_Plates_Into_Dishwasher` and the three `…_MainCamOnly` repositories, which the collection does
not list, have `observation.state.robot_q_current` and `action.robot_q_desired` (36: root position, root quaternion
w, x, y, z, 29 joints), `observation.state.ee_state` and `action.ee_action` (12), `hand_state` and `hand_cmd` (12).
The `MainCamOnly` repositories keep their dataset in a subfolder (`G1_WB_Dex5_<task>/`, which the catalog
source path points to) and have two cameras, `cam_0` and `cam_1`; their `robot_type` is `unitree_g1`, though their
names say Inspire.

In the five sampled repositories ([evidence](../../reports/humanoid-umi-ego-sources.json)), no `action.*` feature
follows the `observation.state.*` feature of the same quantity at the same step or the next one (they are equal at
no more than 26 of 1,051 steps): the actions are commands, not logged states. The README.md does not say whether a command at step t is for t or later.

## Caveats

- **The wrist IR cameras can be blank.** In the two sampled repositories with them, the IR frames read are black and
  `observation.infrared_valid` is 0 at every step; check that flag before using the IR streams.

- The six finger channels are ordered index, middle, ring, little, thumb bend, thumb rotation for Inspire hands and
  thumb bend, thumb rotation, index, middle, ring, little for Brainco hands (0 open, 1 closed); Dex1 has one value a
  hand from 5.5 (open) to 0 (closed). `meta/info.json` names none of them.
- Rotations are roll, pitch and yaw in the end-effector features but quaternions (x, y, z, w) in the base pose, and
  w, x, y, z in the older layout's root.

## Published use and results

No published result in the catalog names this family.

## Checks

<!-- generated:checks -->
- `unitree` (`G1_WBT_Brainco_Adjust_Sickbed`, `G1_WBT_Inspire_Sort_Fruit`, `G1_WBT_Dex1_Put_Clothes_into_Washing_Machine`, `G1_WBT_Inspire_Take_Plates_Into_Dishwasher`, `G1_WBT_Inspire_Pickup_Pillow_MainCamOnly`): Five repositories (Brainco, Inspire, Dex1 and both older-layout kinds), episode 0 each, prepared and read: every non-video feature equals the source Parquet; no action feature follows its state at t or t + 1 (at most 26 of 1,051 steps equal); the wrist IR frames read are black, with observation.infrared_valid 0 at every step. [Report](../../reports/humanoid-umi-ego-sources.json).
<!-- /generated:checks -->
