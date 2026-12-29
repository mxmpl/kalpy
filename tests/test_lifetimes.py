"""Tests that no binding refers to memory that Python can free or that Kaldi reuses"""

import gc
import weakref

import numpy as np
import pytest

from _kalpy import decoder, feat, fstext, gmm, ivector, lat, matrix, util
from _kalpy.matrix import DoubleVector, FloatMatrix
from kalpy.data import MatrixArchive
from kalpy.feat.data import FeatureArchive
from kalpy.gmm.utils import read_gmm_model


def _fst():
    fst = fstext.VectorFst()
    fst.AddState()
    fst.SetStart(0)
    return fst


def _features():
    return FloatMatrix(np.random.default_rng(0).standard_normal((20, 3)))


def _online_features():
    return feat.OnlineMfcc(feat.MfccOptions())


def _likelihoods():
    return decoder.DecodableMatrixScaled(_features(), 1.0)


def _backoff_fst():
    return fstext.BackoffDeterministicOnDemandFst(_fst())


def _plda_stats():
    stats = ivector.PldaStats()
    rng = np.random.default_rng(0)
    for _ in range(10):
        stats.AddSamples(1.0, matrix.DoubleMatrix(rng.standard_normal((5, 3))))
    return stats


# (constructor, arguments that the object refers to), the arguments being made by the factories
KEPT_ALIVE = {
    "FloatSubMatrix": (lambda m: matrix.FloatSubMatrix(m, 0, 2, 0, 2), [_features]),
    "Row": (lambda m: m.Row(0), [_features]),
    "DecodableMatrixScaled": (lambda m: decoder.DecodableMatrixScaled(m, 1.0), [_features]),
    "DecodableMapped": (lambda d: decoder.DecodableMapped([0, 1], d), [_likelihoods]),
    "DecodableSum": (
        lambda d1, d2: decoder.DecodableSum(d1, 0.5, d2, 0.5),
        [_likelihoods, _likelihoods],
    ),
    "DecodableSum list": (
        lambda d1, d2: decoder.DecodableSum([(d1, 0.5), (d2, 0.5)]),
        [_likelihoods, _likelihoods],
    ),
    "LatticeFasterDecoder": (
        lambda f: decoder.LatticeFasterDecoder(f, decoder.LatticeFasterDecoderConfig()),
        [_fst],
    ),
    "SimpleDecoder": (lambda f: decoder.SimpleDecoder(f, 10.0), [_fst]),
    "OnlineCmvn": (lambda s: feat.OnlineCmvn(feat.OnlineCmvnOptions(), s), [_online_features]),
    "OnlineSpliceFrames": (
        lambda s: feat.OnlineSpliceFrames(feat.OnlineSpliceOptions(), s),
        [_online_features],
    ),
    "OnlineCacheFeature": (feat.OnlineCacheFeature, [_online_features]),
    "OnlineAppendFeature": (feat.OnlineAppendFeature, [_online_features, _online_features]),
    "PldaEstimator": (ivector.PldaEstimator, [_plda_stats]),
    "BackoffDeterministicOnDemandFst": (fstext.BackoffDeterministicOnDemandFst, [_fst]),
    "ScaleDeterministicOnDemandFst": (
        lambda f: fstext.ScaleDeterministicOnDemandFst(0.5, f),
        [_backoff_fst],
    ),
    "ComposeDeterministicOnDemandFst": (
        fstext.ComposeDeterministicOnDemandFst,
        [_backoff_fst, _backoff_fst],
    ),
    "CacheDeterministicOnDemandFst": (
        lambda f: fstext.CacheDeterministicOnDemandFst(f, 100),
        [_backoff_fst],
    ),
}


def _check_kept_alive(construct, arguments):
    """The arguments must live exactly as long as the object. Empties the list of arguments."""
    refs = [weakref.ref(argument) for argument in arguments]
    obj = construct(*arguments)
    arguments.clear()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    del obj
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("name", KEPT_ALIVE)
def test_arguments_kept_alive(name):
    construct, factories = KEPT_ALIVE[name]
    _check_kept_alive(construct, [factory() for factory in factories])


@pytest.mark.parametrize(
    "construct",
    [
        lambda am, tm, feats: gmm.DecodableAmDiagGmm(am, tm, feats, -1.0),
        lambda am, tm, feats: gmm.DecodableAmDiagGmmScaled(am, tm, feats, 0.1),
        lambda am, tm, feats: gmm.DecodableAmDiagGmmScaledMasked(am, tm, feats, [[-1]] * 20, 0.1),
    ],
)
def test_gmm_decodable(mono_model_path, construct):
    transition_model, acoustic_model = read_gmm_model(mono_model_path)
    features = FloatMatrix(np.zeros((20, acoustic_model.Dim())))
    expected = construct(acoustic_model, transition_model, features).LogLikelihood(3, 1)
    arguments = [acoustic_model, transition_model, features]
    del acoustic_model, transition_model, features

    decodable = construct(*arguments)
    refs = [weakref.ref(argument) for argument in arguments]
    arguments.clear()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert decodable.LogLikelihood(3, 1) == expected


def _decoder():
    return decoder.LatticeFasterDecoder(_fst(), decoder.LatticeFasterDecoderConfig())


@pytest.mark.parametrize(
    "make_owner, get",
    [
        (lambda _: feat.WaveData(16000, _features()), lambda wave: wave.Data()),
        (lambda path: read_gmm_model(path)[0], lambda model: model.GetTopo()),
        (lambda _: _decoder(), lambda d: d.GetOptions()),
    ],
    ids=["WaveData", "TransitionModel", "LatticeFasterDecoder"],
)
def test_references_keep_their_owner_alive(mono_model_path, make_owner, get):
    owner = make_owner(mono_model_path)
    ref = weakref.ref(owner)
    value = get(owner)
    del owner
    gc.collect()
    assert ref() is not None
    del value
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("mutable", [False, True])
def test_arc_iterator(mutable):
    def make_lattice():
        lattice = lat.Lattice()
        lattice.AddState()
        lattice.AddState()
        lattice.SetStart(0)
        lattice.AddArc(0, lat.LatticeArc(1, 2, fstext.LatticeWeight(0.5, 1.5), 1))
        return lattice

    iterator_type = lat.LatticeMutableArcIterator if mutable else lat.LatticeArcIterator
    _check_kept_alive(lambda lattice: iterator_type(lattice, 0), [make_lattice()])
    _check_kept_alive(lat.LatticeStateIterator, [make_lattice()])

    # the arc keeps the iterator alive, that keeps the lattice alive
    arc = iterator_type(make_lattice(), 0).Value()
    gc.collect()
    others = [make_lattice() for _ in range(100)]
    assert (arc.ilabel, arc.olabel, arc.nextstate) == (1, 2, 1)
    assert (arc.weight.Value1(), arc.weight.Value2()) == (0.5, 1.5)
    del others


def test_plda_estimate():
    config = ivector.PldaEstimationConfig()
    estimator = ivector.PldaEstimator(_plda_stats())
    plda = estimator.estimate(config)
    expected = ivector.Plda()
    ivector.PldaEstimator(_plda_stats()).Estimate(config, expected)
    others = [ivector.PldaEstimator(_plda_stats()).estimate(config) for _ in range(5)]
    vector = DoubleVector([1.0, 2.0, 3.0])
    outputs = []
    for model in (plda, expected):
        output = DoubleVector(3)
        model.TransformIvector(ivector.PldaConfig(), vector, 1, output)
        outputs.append(output.numpy().copy())
    assert np.array_equal(*outputs)
    del others


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    """Path of an archive of three matrices, and the matrices"""
    path = tmp_path_factory.mktemp("lifetimes") / "feats"
    rng = np.random.default_rng(0)
    data = {key: rng.standard_normal((50, 13)).astype(np.float32) for key in "abc"}
    writer = util.BaseFloatMatrixWriter(f"ark,scp:{path}.ark,{path}.scp")
    for key, value in data.items():
        writer.Write(key, FloatMatrix(value))
    writer.Close()
    return path, data


@pytest.mark.parametrize("archive_type", [MatrixArchive, FeatureArchive])
@pytest.mark.parametrize("extension", ["ark", "scp"])
def test_archive_values_are_copies(archive, archive_type, extension):
    path, data = archive
    feature_archive = archive_type(f"{path}.{extension}")

    values = dict(feature_archive)
    others = [FloatMatrix(50, 13) for _ in range(10)]
    assert values.keys() == data.keys()
    for key in data:
        assert np.array_equal(values[key].numpy(), data[key])

    first, second = feature_archive["a"], feature_archive["b"]
    feature_archive.close()
    assert np.array_equal(first.numpy(), data["a"])
    assert np.array_equal(second.numpy(), data["b"])
    del others
