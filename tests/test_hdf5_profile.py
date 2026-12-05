import json

import h5py
import numpy as np
import pytest

from epishelf import DataError, RobotDataset


def test_maniskill_transition_alignment_and_identity(tmp_path):
    path = tmp_path / "trajectory.h5"
    with h5py.File(path, "w") as f:
        f["traj_0/actions"] = np.arange(24).reshape(3, 8)
        f["traj_0/env_states/actors/cube"] = np.arange(52).reshape(4, 13)
        f["traj_0/success"] = np.array([False, False, True])
    identity = {
        "commit_info": {"commit_id": "652ad9353c0223507a938f0e8d990dd6f1c771ad"},
        "env_info": {"env_id": "PickCube-v1", "env_kwargs": {"control_mode": "pd_joint_pos"}},
    }
    path.with_suffix(".json").write_text(json.dumps(identity))
    ds = RobotDataset.open(path, profile="maniskill/pickcube-motionplanning@1")
    indexed = ds.collection(source="fixture/maniskill", revision="1")
    assert indexed.dataset()[0].id == ds[0].id
    ep = ds[0]
    assert ep["env_states/actors/cube"].spec.kind == "privileged_state"
    assert len(ep["actions"]) + 1 == len(ep["env_states/actors/cube"])
    view = ds.view(anchor="actions", offsets={"actions": [0], "env_states/actors/cube": [0, 1]})
    for item, i in zip(view.__getitems__([2, 0, 2]), [2, 0, 2]):
        for key in item.values:
            np.testing.assert_array_equal(item.values[key], view[i].values[key])
    assert view[2].source_indices["env_states/actors/cube"] == (2, 3)
    identity["env_info"]["env_kwargs"]["control_mode"] = "pd_ee_delta_pose"
    path.with_suffix(".json").write_text(json.dumps(identity))
    with pytest.raises(DataError, match="identity/controller"):
        RobotDataset.open(path, profile="maniskill/pickcube-motionplanning@1")


def test_hdf5_batch_duplicates_and_empty(tmp_path):
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f["actions"] = np.arange(10).reshape(5, 2)
    ep = RobotDataset.open(path)[0]
    assert ep.read_many({"actions": []}) == {"actions": []}
    result = ep.read_many({"actions": [4, 1, 4]})["actions"]
    np.testing.assert_array_equal(result, [[8, 9], [2, 3], [8, 9]])
    result[0][0] = -1
    assert result[2][0] == 8
