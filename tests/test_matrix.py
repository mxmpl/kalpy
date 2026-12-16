import numpy as np
import pytest

from _kalpy.matrix import FloatMatrix


def test_casting():
    t = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
    mat = FloatMatrix()
    mat.from_numpy(t)
    print(mat.Stride())
    assert mat.NumRows() == 2
    assert mat.NumCols() == 3
    assert np.all(mat.numpy() == t)


def test_numpy_constructors():
    from _kalpy.matrix import DoubleMatrix, DoubleVector, FloatVector

    data = np.arange(6, dtype=np.float64).reshape(2, 3)
    for matrix_type, dtype in ((FloatMatrix, np.float32), (DoubleMatrix, np.float64)):
        # any dtype and memory layout, copied
        for array in (data, data.astype(np.int16), np.asfortranarray(data), data.T.copy().T):
            mat = matrix_type(array)
            assert mat.numpy().dtype == dtype
            assert np.array_equal(mat.numpy(), data)
        array = data.copy()
        mat = matrix_type(array)
        array[0, 0] = 10
        assert mat.numpy()[0, 0] == 0
        assert matrix_type(np.zeros((0, 0))).NumRows() == 0
        # the other constructors are unchanged
        assert matrix_type(2, 3).numpy().shape == (2, 3)
        assert np.array_equal(matrix_type(matrix_type(data)).numpy(), data)

        with pytest.raises(ValueError, match="2-dimensional"):
            matrix_type(np.zeros(3))
        with pytest.raises(ValueError, match="single zero dimension"):
            matrix_type(np.zeros((3, 0)))
        with pytest.raises(ValueError, match="single zero dimension"):
            matrix_type().from_numpy(np.zeros((0, 3)))
        with pytest.raises(ValueError, match="2-dimensional"):
            matrix_type().from_numpy(np.zeros(3))

    for vector_type, dtype in ((FloatVector, np.float32), (DoubleVector, np.float64)):
        # a list, another dtype, a non-contiguous array
        for array in ([1, 3, 5], np.array([1, 3, 5], dtype=np.int64), np.arange(1, 7)[::2]):
            vec = vector_type(array)
            assert vec.numpy().dtype == dtype
            assert vec.numpy().tolist() == [1, 3, 5]
        # an int is a size, a 1-element array is data
        assert vector_type(3).Dim() == 3
        assert vector_type(np.int64(3)).Dim() == 3
        assert vector_type(np.array([2.5])).numpy().tolist() == [2.5]
        assert vector_type(vector_type([1, 2])).numpy().tolist() == [1, 2]

        with pytest.raises(ValueError, match="1-dimensional"):
            vector_type(np.zeros((2, 2)))


def test_sub_views_keep_their_buffer_alive():
    import gc

    from _kalpy.matrix import FloatSubMatrix, FloatSubVector

    view = FloatSubMatrix(np.arange(6, dtype=np.float32).reshape(2, 3))
    vector = FloatSubVector(np.arange(4, dtype=np.float32))
    gc.collect()
    np.zeros(1000, dtype=np.float32)  # reuse freed memory, if any
    assert np.array_equal(view.numpy(), np.arange(6).reshape(2, 3))
    assert np.array_equal(vector.numpy(), np.arange(4))
