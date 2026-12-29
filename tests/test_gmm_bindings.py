"""Tests of the GMM and LVTLN bindings that return Kaldi's out-parameters"""

import numpy as np
import pytest

from _kalpy import gmm, transform
from _kalpy.matrix import FloatMatrix, FloatVector


@pytest.fixture(scope="module")
def feats():
    rng = np.random.default_rng(0)
    return FloatMatrix(rng.standard_normal((200, 3)))


@pytest.fixture(scope="module")
def diag_gmm():
    rng = np.random.default_rng(1)
    num_gauss, dim = 8, 3
    model = gmm.DiagGmm()
    model.Resize(num_gauss, dim)
    model.SetWeights(FloatVector(np.full(num_gauss, 1 / num_gauss)))
    model.SetInvVarsAndMeans(
        FloatMatrix(1 / rng.uniform(0.5, 2, (num_gauss, dim))),
        FloatMatrix(rng.standard_normal((num_gauss, dim))),
    )
    model.ComputeGconsts()
    return model


@pytest.mark.parametrize("num_gselect", [1, 3, 8, 10])
def test_gaussian_selection_preselect(diag_gmm, feats, num_gselect):
    preselect = list(range(diag_gmm.NumGauss()))

    # without preselection, as computed by GaussianSelection
    expected, expected_loglike = diag_gmm.gaussian_selection(feats, num_gselect)

    loglike = 0.0
    for i in range(feats.NumRows()):
        selected, frame_loglike = diag_gmm.gaussian_selection_preselect(
            feats.Row(i), preselect, num_gselect
        )
        assert selected == expected[i]
        loglike += frame_loglike
    assert loglike == pytest.approx(expected_loglike, rel=1e-5)

    # a partial preselection
    selected, _ = diag_gmm.gaussian_selection_preselect(feats.Row(0), [5, 2, 7], num_gselect)
    assert set(selected) <= {5, 2, 7}
    assert len(selected) == min(num_gselect, 3)

    with pytest.raises(ValueError, match="out of range"):
        diag_gmm.gaussian_selection_preselect(feats.Row(0), [8], num_gselect)
    with pytest.raises(ValueError, match="dimension"):
        diag_gmm.gaussian_selection_preselect(FloatVector(2), preselect, num_gselect)


@pytest.mark.parametrize("num_gselect", [1, 3, 8, 10])
@pytest.mark.parametrize("model_type", ["diag", "full"])
def test_gaussian_selection_preselect_partial(diag_gmm, feats, model_type, num_gselect):
    model = diag_gmm
    if model_type == "full":
        model = gmm.FullGmm()
        model.CopyFromDiagGmm(diag_gmm)

    # in any order, with duplicates: last + 1 - first is the number of indices
    # in [5, 2, 7] and [1, 1, 3], as in a contiguous range
    for preselect in (list(range(8)), [2, 5, 7], [5, 2, 7], [1, 1, 3], [4]):
        for i in range(20):
            loglikes = FloatVector(8)
            model.LogLikelihoods(feats.Row(i), loglikes)
            loglikes = loglikes.numpy()
            expected = sorted(set(preselect), key=lambda g: -loglikes[g])[:num_gselect]

            selected, loglike = model.gaussian_selection_preselect(
                feats.Row(i), preselect, num_gselect
            )
            assert selected == expected
            assert loglike == pytest.approx(np.logaddexp.reduce(loglikes[expected]), rel=1e-5)

    with pytest.raises(ValueError, match="empty"):
        model.gaussian_selection_preselect(feats.Row(0), [], num_gselect)
    with pytest.raises(ValueError, match="out of range"):
        model.gaussian_selection_preselect(feats.Row(0), [8], num_gselect)
    with pytest.raises(ValueError, match="dimension"):
        model.gaussian_selection_preselect(FloatVector(2), [0], num_gselect)


@pytest.mark.parametrize("model_type", ["diag", "full"])
def test_split_and_merge_history(diag_gmm, model_type):
    model = gmm.DiagGmm(diag_gmm)
    if model_type == "full":
        model = gmm.FullGmm()
        model.CopyFromDiagGmm(diag_gmm)
    # the component that is split, for each new one
    history = model.Split(10, 0.01)
    assert len(history) == 2
    assert model.NumGauss() == 10
    # the pairs of merged components, appended to the given history
    merged = model.Merge(8, history)
    assert merged[:2] == history
    assert len(merged) == 2 + 2 * 2
    assert model.NumGauss() == 8


def test_update_flags():
    flags = gmm.GmmUpdateFlags.kGmmMeans | gmm.GmmUpdateFlags.kGmmVariances
    assert flags == 3
    assert gmm.GmmUpdateFlags.kGmmAll & gmm.GmmUpdateFlags.kGmmWeights
    # the accumulator adds the flags the update needs (weights here)
    accs = gmm.AccumDiagGmm(gmm.DiagGmm(2, 3), flags)
    assert accs.Flags() == gmm.AugmentGmmFlags(flags) == flags | gmm.GmmUpdateFlags.kGmmWeights


@pytest.fixture(scope="module")
def lvtln_stats(diag_gmm, feats):
    dim = feats.NumCols()
    lvtln = transform.LinearVtln(dim, 3, 1)
    rng = np.random.default_rng(2)
    for i in (0, 2):
        lvtln.SetTransform(i, FloatMatrix(np.eye(dim) + 0.1 * rng.standard_normal((dim, dim))))

    accs = transform.FmllrDiagGmmAccs(dim)
    for i in range(feats.NumRows()):
        accs.AccumulateForGmm(diag_gmm, feats.Row(i), 1.0)
    return lvtln, accs


def _class_search(lvtln, accs, norm_type, logdet_scale):
    """Port of LinearVtln::ComputeTransform's search over the classes"""
    dim = lvtln.Dim()
    unit = FloatMatrix(np.eye(dim, dim + 1))
    old_objf = transform.FmllrAuxFuncDiagGmm(unit, accs)
    best = None
    for i in range(lvtln.NumClasses()):
        A = FloatMatrix(dim, dim)
        lvtln.GetTransform(i, A)
        accs_tmp = transform.FmllrDiagGmmAccs(accs)
        transform.ApplyFeatureTransformToStats(A, accs_tmp)
        trans = FloatMatrix(dim, dim + 1)
        transform.ComputeFmllrMatrixDiagGmm(unit, accs_tmp, norm_type, 100, trans)
        product = FloatMatrix(dim, dim + 1)
        transform.ComposeTransforms(trans, A, False, product)
        logdet = np.linalg.slogdet(A.numpy().astype(np.float64))[1]
        objf = (
            transform.FmllrAuxFuncDiagGmm(product, accs)
            + accs.beta_ * (logdet_scale - 1.0) * logdet
        )
        if best is None or objf > best[0]:
            best = (objf, i, product, logdet)
    objf, class_idx, Ws, logdet = best
    return Ws, class_idx, logdet, objf - old_objf


@pytest.mark.parametrize("norm_type", ["none", "offset", "diag"])
@pytest.mark.parametrize("logdet_scale", [0.0, 1.0])
def test_compute_transform(lvtln_stats, norm_type, logdet_scale):
    lvtln, accs = lvtln_stats
    dim = lvtln.Dim()
    Ws, class_idx, logdet, objf_impr, count = lvtln.compute_transform(
        accs, norm_type, logdet_scale
    )

    # the transform is the one of the bound ComputeTransform, which drops the other outputs
    expected = FloatMatrix(dim, dim + 1)
    lvtln.ComputeTransform(accs, norm_type, logdet_scale, expected, 0, 0.0, 0.0, 0.0)
    assert np.array_equal(Ws.numpy(), expected.numpy())

    expected_Ws, expected_class, expected_logdet, expected_impr = _class_search(
        lvtln, accs, norm_type, logdet_scale
    )
    assert class_idx == expected_class
    assert Ws.numpy() == pytest.approx(expected_Ws.numpy(), abs=1e-5)
    assert logdet == pytest.approx(expected_logdet, abs=1e-5)
    assert objf_impr == pytest.approx(expected_impr, rel=1e-4)
    assert count == pytest.approx(accs.beta_)


def test_compute_transform_no_stats(lvtln_stats):
    lvtln, _ = lvtln_stats
    dim = lvtln.Dim()
    accs = transform.FmllrDiagGmmAccs(dim)
    Ws, class_idx, _, objf_impr, count = lvtln.compute_transform(accs, "offset", 1.0)
    assert class_idx == 1  # the default class
    assert np.array_equal(Ws.numpy(), np.eye(dim, dim + 1))
    assert objf_impr == count == 0

    with pytest.raises(RuntimeError, match="norm_type should be"):
        lvtln.compute_transform(accs, "spam", 1.0)
    with pytest.raises(ValueError, match="dimension"):
        lvtln.compute_transform(transform.FmllrDiagGmmAccs(dim + 1), "offset", 1.0)
    with pytest.raises(ValueError, match="not initialized"):
        transform.LinearVtln().compute_transform(accs, "offset", 1.0)
