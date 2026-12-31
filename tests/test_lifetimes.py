"""Tests that no binding refers to memory that Python can free or that Kaldi reuses"""

import gc
import sys
import weakref

import numpy as np
import pytest

from _kalpy import decoder, feat, fstext, gmm, ivector, lat, lm, matrix, tree, util
from _kalpy.matrix import DoubleVector, FloatMatrix
from kalpy.data import MatrixArchive
from kalpy.feat.data import FeatureArchive
from kalpy.gmm.utils import read_gmm_model, read_tree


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
    "DecodableSumScaled": (
        lambda d1, d2: decoder.DecodableSumScaled(d1, 0.5, d2, 0.5, 2.0),
        [_likelihoods, _likelihoods],
    ),
    "DecodableSumScaled list": (
        lambda d1, d2: decoder.DecodableSumScaled([(d1, 0.5), (d2, 0.5)], 2.0),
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


@pytest.mark.parametrize(
    "construct, scale",
    [
        (decoder.DecodableSum, 1.0),
        (lambda decodables: decoder.DecodableSumScaled(decodables, 2.0), 2.0),
    ],
    ids=["DecodableSum", "DecodableSumScaled"],
)
def test_decodable_sum_keeps_its_items_alive(construct, scale):
    expected = scale * (0.5 + 0.25) * _likelihoods().LogLikelihood(3, 1)
    refs = []

    def items():
        for weight in (0.5, 0.25):
            decodable = _likelihoods()
            refs.append(weakref.ref(decodable))
            yield decodable, weight

    # the list is modified after the construction, the generator owns nothing
    decodables = list(items())
    sums = [construct(decodables), construct(items())]
    decodables.clear()
    gc.collect()
    assert len(refs) == 4 and all(ref() is not None for ref in refs)
    for decodable in sums:
        assert decodable.LogLikelihood(3, 1) == pytest.approx(expected)
    del decodable
    sums.clear()
    gc.collect()
    assert all(ref() is None for ref in refs)

    with pytest.raises(ValueError):
        construct([])
    for invalid in ([(None, 1.0)], [_likelihoods()], [("a", 1.0)]):
        with pytest.raises(TypeError):
            construct(invalid)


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


def _numbered_fst(num_states=5):
    fst = fstext.VectorFst()
    for _ in range(num_states):
        fst.AddState()
    fst.SetStart(0)
    return fst


def _delete_and_check(objects, fst):
    """Deleting objects that were given the FST must leave it usable, and freed only once"""
    objects.clear()
    gc.collect()
    others = [_numbered_fst(7) for _ in range(100)]
    assert fst.NumStates() == 5
    del fst
    gc.collect()
    del others


def test_decoders_copy_their_fst(mono_model_path):
    transition_model, _ = read_gmm_model(mono_model_path)
    fst = _numbered_fst()
    incremental_config = decoder.LatticeIncrementalDecoderConfig()
    objects = [
        decoder.LatticeFasterOnlineDecoder(decoder.LatticeFasterDecoderConfig(), fst),
        decoder.LatticeIncrementalDecoder(incremental_config, fst, transition_model),
        decoder.LatticeIncrementalOnlineDecoder(incremental_config, fst, transition_model),
    ]
    _delete_and_check(objects, fst)


@pytest.mark.parametrize(
    "decoder_type", [decoder.LatticeIncrementalDecoder, decoder.LatticeIncrementalOnlineDecoder]
)
def test_incremental_decoders_keep_their_config_alive(mono_model_path, decoder_type):
    """They copy their config, but their determinizer refers to the original"""

    def arguments():
        transition_model, _ = read_gmm_model(mono_model_path)
        return [decoder.LatticeIncrementalDecoderConfig(), transition_model]

    _check_kept_alive(lambda config, model: decoder_type(config, _fst(), model), arguments())
    _check_kept_alive(
        lambda fst, config, model: decoder_type(fst, model, config), [_fst(), *arguments()]
    )


def test_training_graph_compiler_copies_its_fst(mono_model_path, mono_tree_path):
    transition_model, _ = read_gmm_model(mono_model_path)
    fst = _numbered_fst()
    options = decoder.TrainingGraphCompilerOptions()
    objects = [
        decoder.TrainingGraphCompiler(
            transition_model, read_tree(mono_tree_path), fst, [], options
        )
        for _ in range(2)
    ]
    _delete_and_check(objects, fst)


def test_training_graph_compiler_without_lexicon(mono_model_path, mono_tree_path):
    """Without a lexicon FST, the compiler can still use an external LG"""
    transition_model, _ = read_gmm_model(mono_model_path)
    phone_fst = fstext.VectorFst.from_string(_epsilon_fst().write_to_string())
    options = decoder.TrainingGraphCompilerOptions()
    graphs = []
    for lexicon_fst in (None, _numbered_fst()):
        compiler = decoder.TrainingGraphCompiler(
            transition_model, read_tree(mono_tree_path), lexicon_fst, [], options
        )
        graphs.append(compiler.CompileGraphFromLG(phone_fst))
        del compiler
        gc.collect()
    assert graphs[0].NumStates() > 0
    assert graphs[0].write_to_string() == graphs[1].write_to_string()


def test_gmm_decodable_copies_its_features(mono_model_path):
    transition_model, acoustic_model = read_gmm_model(mono_model_path)
    data = np.random.default_rng(0).standard_normal((20, acoustic_model.Dim()))
    features = FloatMatrix(data)
    expected = gmm.DecodableAmDiagGmmScaled(acoustic_model, transition_model, features, 0.1)
    decodable = gmm.DecodableAmDiagGmmScaled(acoustic_model, transition_model, 0.1, -1.0, features)
    assert decodable.LogLikelihood(3, 1) == expected.LogLikelihood(3, 1)
    del decodable, expected
    gc.collect()
    assert np.array_equal(features.numpy(), data.astype(np.float32))


def test_context_dependency_copies_its_map(tmp_path):
    path = tmp_path / "map"
    path.write_text("CE 5 ")
    stream = util.Input()
    stream.Open(str(path))
    event_map = tree.EventMap.Read(stream.Stream(), False)
    trees = [tree.ContextDependency(3, 1, event_map) for _ in range(2)]
    assert trees[0].NumPdfs() == 6
    del trees[0]
    gc.collect()
    assert trees[0].NumPdfs() == 6
    del trees, event_map
    gc.collect()


def _write_rnnlm(path):
    """Smallest model that Kaldi can read: 2 words, 1 class, 1 hidden unit, and zero weights"""
    header = {
        "version": 10,
        "file format": 0,
        "training data file": "none",
        "validation data file": "none",
        "last probability of validation data": 0,
        "number of finished iterations": 0,
        "current position in training data": 0,
        "current probability of training data": 0,
        "save after processing # words": 0,
        "# of training words": 2,
        "input layer size": 3,
        "hidden layer size": 1,
        "compression layer size": 0,
        "output layer size": 3,
        "direct connections": 0,
        "direct order": 0,
        "bptt": 0,
        "bptt block": 0,
        "vocabulary size": 2,
        "class size": 1,
        "old classes": 0,
        "independent sentences mode": 0,
        "starting learning rate": 0.1,
        "current learning rate": 0.1,
        "learning rate decrease": 0,
    }
    lines = [f"{key}: {value}" for key, value in header.items()]
    lines += ["Vocabulary:", "0 1 </s> 0", "1 1 a 0", "Hidden layer activation:", "0"]
    lines += ["Weights 0->1:", "0 0 0", "Weights 1->2:", "0 0 0", "Direct connections:", ""]
    path.write_text("\n".join(lines))


def test_rnnlm_fst_keeps_its_model_alive(tmp_path):
    _write_rnnlm(tmp_path / "rnnlm")
    (tmp_path / "words.txt").write_text("<eps> 0\na 1\n")
    model = lm.KaldiRnnlmWrapper(
        lm.KaldiRnnlmWrapperOpts(), "", str(tmp_path / "words.txt"), str(tmp_path / "rnnlm")
    )
    assert model.GetHiddenLayerSize() == 1
    arguments = [model]
    del model
    _check_kept_alive(lambda model: lm.RnnlmDeterministicFst(3, model), arguments)


def test_arpa_compiler_fst():
    compiler = lm.ArpaLmCompiler(lm.ArpaParseOptions(), 0, None)
    ref = weakref.ref(compiler)
    fst = compiler.MutableFst()
    del compiler
    gc.collect()
    assert ref() is not None
    assert fst.NumStates() == 0
    del fst
    gc.collect()
    assert ref() is None


def test_read_fsts_are_owned_by_python(tmp_path):
    fst = _numbered_fst()
    path = str(tmp_path / "fst")
    fst.Write(path)

    read = [
        fstext.VectorFst.from_string(fst.write_to_string()),
        fstext.VectorFst.Read(path),
        fstext.ReadFstKaldi(path),
        fstext.ReadFstKaldiGeneric(path),
    ]
    read.append(fstext.CastOrConvertToVectorFst(read[-1]))
    const_fst = fstext.ConstFst(fst)
    read.append(fstext.ConstFst.from_string(const_fst.write_to_string()))
    read.append(fstext.CastOrConvertToVectorFst(const_fst))
    assert all(isinstance(x, fstext.VectorFst) for x in read[:5] + read[6:])
    for i in range(len(read)):
        assert all(x.NumStates() == 5 for x in read)
        del read[0]
        gc.collect()
    assert const_fst.NumStates() == 5


def test_read_fsts_are_freed():
    resource = pytest.importorskip("resource")
    fst = _numbered_fst(100000)
    data = fst.write_to_string()
    size = len(data)

    def peak():
        """Peak memory in bytes"""
        unit = 1 if sys.platform == "darwin" else 1024
        return unit * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    for _ in range(5):
        fstext.VectorFst.from_string(data)
    before = peak()
    for _ in range(100):
        fstext.VectorFst.from_string(data)
    # leaking them would take at least 100 times the size of the serialized FST
    assert peak() - before < 20 * size


def _epsilon_fst():
    """0 -1-> 1 -eps-> 2, 2 being final"""
    pynini = pytest.importorskip("pynini")
    fst = pynini.Fst()
    fst.add_states(3)
    fst.set_start(0)
    fst.set_final(2)
    one = pynini.Weight.one(fst.weight_type())
    fst.add_arc(0, pynini.Arc(1, 1, one, 1))
    fst.add_arc(1, pynini.Arc(0, 0, one, 2))
    return fst


def test_rm_eps_local_in_place():
    results = []
    for use_log in (False, True):
        fst = fstext.VectorFst.from_string(_epsilon_fst().write_to_string())
        fstext.fst_rm_eps_local(fst, use_log=use_log)
        gc.collect()
        results.append((fst.NumStates(), sum(fst.NumArcs(s) for s in range(fst.NumStates()))))
        del fst
        gc.collect()
    assert results[0] == results[1] == (2, 1)


def test_kalpy_training_graph_compiler(mono_model_path, mono_tree_path, dictionary_path):
    pytest.importorskip("pynini")
    from kalpy.decoder.training_graphs import TrainingGraphCompiler
    from kalpy.fstext.lexicon import LexiconCompiler

    lexicon = LexiconCompiler(position_dependent_phones=False)
    lexicon.load_pronunciations(dictionary_path)
    text = "this is the acoustic corpus"

    def compile_fst(compiler, **kwargs):
        return compiler.compile_fst(text, **kwargs).write_to_string()

    compiler = TrainingGraphCompiler(mono_model_path, mono_tree_path, lexicon)
    interjections = {"interjection_words": ["um"]}
    first = compile_fst(compiler, **interjections)
    graph = compile_fst(compiler)
    # the Kaldi compiler, created for the previous graph, doesn't modify the lexicon FST
    assert compile_fst(compiler, **interjections) == first
    del compiler
    gc.collect()

    class KaldiLexicon:
        """Gives a VectorFst instead of a pynini one"""

        fst = fstext.VectorFst.from_pynini(lexicon.fst)
        disambiguation = lexicon.disambiguation
        word_table = lexicon.word_table

        def __getattr__(self, name):
            return getattr(lexicon, name)

    for _ in range(2):
        compiler = TrainingGraphCompiler(mono_model_path, mono_tree_path, KaldiLexicon())
        assert compile_fst(compiler) == graph
        del compiler
        gc.collect()
