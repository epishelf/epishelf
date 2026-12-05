import numpy as np
import pytest

from epishelf import DataError
from epishelf.semantics import calvin_action_spec, check_calvin_action_pair


def test_calvin_relative_labels_clip_and_wrap():
    observed = np.asarray([0, 0, 0, np.pi - 0.01, 0, 0])
    target = np.asarray([0.01, -0.1, 0, -np.pi + 0.01, 0.025, 0, -1])
    relative = np.asarray([0.5, -1, 0, 0.4, 0.5, 0, -1])
    result = check_calvin_action_pair(target, relative, observed)
    assert result["clipped_dimensions"] == 1
    assert calvin_action_spec("actions").components[0].units == "m"
    assert calvin_action_spec("rel_actions").components[0].units == "1"
    with pytest.raises(DataError):
        check_calvin_action_pair(target, relative + 0.2, observed)


def test_profile_rejects_unknown_shape():
    with pytest.raises(DataError):
        calvin_action_spec("actions").validate(np.ones(8))
