import numpy as np
import pytest

from _kalpy.feat import select_voiced_frames
from _kalpy.matrix import FloatMatrix, FloatVector


def test_select_voiced_frames():
    feats, voiced = FloatMatrix(), FloatVector()
    feats.from_numpy(np.arange(4, dtype=np.float32)[:, None])
    voiced.from_numpy(np.array([0, 1, 0, 1], dtype=np.float32))
    selected = select_voiced_frames(feats, voiced)
    np.testing.assert_array_equal(selected.numpy()[:, 0], [1, 3])
    with pytest.raises(ValueError):
        select_voiced_frames(selected, voiced)
