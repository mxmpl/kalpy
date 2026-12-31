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

        with pytest.raises(ValueError):
            matrix_type(np.zeros(3))
        with pytest.raises(ValueError):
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

        with pytest.raises(ValueError):
            vector_type(np.zeros((2, 2)))


def test_sub_views_keep_their_buffer_alive():
    import gc
    import weakref

    from _kalpy.matrix import DoubleSubMatrix, DoubleSubVector, FloatSubMatrix, FloatSubVector

    for view_type, dtype, shape in (
        (FloatSubMatrix, np.float32, (2, 3)),
        (FloatSubVector, np.float32, (4,)),
        (DoubleSubMatrix, np.float64, (2, 3)),
        (DoubleSubVector, np.float64, (4,)),
    ):
        array = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        expected = array.copy()
        ref = weakref.ref(array)
        view = view_type(array)
        del array
        gc.collect()
        assert ref() is not None
        assert np.array_equal(view.numpy(), expected)
        del view
        gc.collect()
        assert ref() is None


def test_sub_views_keep_their_matrix_alive():
    import gc

    from _kalpy.matrix import DoubleMatrix, DoubleSubVector, FloatSubMatrix, FloatSubVector

    # large enough for the freed memory to be overwritten or unmapped
    data = np.arange(300000).reshape(300, 1000)
    sub_matrix = FloatSubMatrix(FloatMatrix(data), 1, 200, 2, 900)
    float_row = FloatSubVector(FloatMatrix(data), 3)
    double_row = DoubleSubVector(DoubleMatrix(data), 3)
    views = []
    for matrix_type in (FloatMatrix, DoubleMatrix):
        views.append((matrix_type(data).Row(3), data[3]))
        views.append((matrix_type(data).Range(1, 200, 2, 900), data[1:201, 2:902]))
        views.append((matrix_type(data).RowRange(1, 200), data[1:201]))
        views.append((matrix_type(data).ColRange(2, 900), data[:, 2:902]))
    gc.collect()
    others = [FloatMatrix(300, 1000), FloatMatrix(300, 1000), DoubleMatrix(300, 1000)]
    assert np.array_equal(sub_matrix.numpy(), data[1:201, 2:902])
    assert np.array_equal(float_row.numpy(), data[3])
    assert np.array_equal(double_row.numpy(), data[3])
    for view, expected in views:
        assert np.array_equal(view.numpy(), expected)
    del others

    # still views, not copies
    matrix = FloatMatrix(data)
    FloatSubMatrix(matrix, 0, 2, 0, 2).SetZero()
    assert np.all(matrix.numpy()[:2, :2] == 0)
    assert matrix.numpy()[2, 2] == data[2, 2]
