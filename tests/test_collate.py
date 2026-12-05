import numpy as np
import pytest

from epishelf import DataError, Sample, collate_samples


def sample(values):
    return Sample(
        "ep",
        0,
        {"x": values},
        {"x": np.asarray([v is not None for v in values])},
        {"x": tuple(None if v is None else i for i, v in enumerate(values))},
    )


def test_collate_preserves_masks():
    result = collate_samples(
        [
            sample([None, np.asarray([1.0, 2.0])]),
            sample([np.asarray([3.0, 4.0]), np.asarray([5.0, 6.0])]),
        ]
    )
    assert result["values"]["x"].shape == (2, 2, 2)
    assert result["masks"]["x"].tolist() == [[False, True], [True, True]]
    assert result["values"]["x"][0, 0].tolist() == [0, 0]


def test_collate_rejects_ragged_and_unknown_padding():
    with pytest.raises(DataError):
        collate_samples([sample([np.zeros(2)]), sample([np.zeros(3)])])
    with pytest.raises(DataError):
        collate_samples([sample([None])])
