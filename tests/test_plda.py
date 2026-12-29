import numpy as np
import pytest

from _kalpy.ivector import Plda, PldaEstimationConfig, PldaEstimator, PldaStats
from _kalpy.matrix import DoubleMatrix, DoubleVector
from kalpy.ivector.plda import PldaScorer
from kalpy.utils import write_kaldi_object

NUM_SPEAKERS, DIM = 20, 4


def _vector(array):
    vector = DoubleVector()
    vector.from_numpy(array)
    return vector


@pytest.fixture(scope="module")
def scorer(tmp_path_factory):
    """PLDA scorer with well separated speakers, and the ivector of each speaker"""
    rng = np.random.default_rng(0)
    means = 3 * rng.standard_normal((NUM_SPEAKERS, DIM))
    stats = PldaStats()
    for mean in means:
        samples = DoubleMatrix()
        samples.from_numpy(mean + rng.standard_normal((6, DIM)))
        stats.AddSamples(1.0, samples)
    stats.Sort()
    plda = Plda()
    PldaEstimator(stats).Estimate(PldaEstimationConfig(), plda)
    path = tmp_path_factory.mktemp("plda") / "plda"
    write_kaldi_object(plda, path)

    scorer = PldaScorer(path)
    scorer.speaker_ids = [f"speaker{i}" for i in range(NUM_SPEAKERS)]
    scorer.speaker_ivectors = plda.transform_ivectors(
        [_vector(x) for x in means], [6] * NUM_SPEAKERS
    )
    return scorer, [plda.transform_ivector(_vector(x), 1) for x in means]


@pytest.mark.parametrize("num_examples", [None, [6] * NUM_SPEAKERS])
@pytest.mark.parametrize(
    "convert", [lambda x: x, lambda x: x.numpy().copy()], ids=["kaldi", "numpy"]
)
def test_classify_speaker(scorer, convert, num_examples):
    scorer, ivectors = scorer
    scorer.num_speaker_examples = num_examples
    speakers = [scorer.classify_speaker(convert(ivector))[0] for ivector in ivectors]
    assert speakers == scorer.speaker_ids


def test_score_uses_num_enroll_utts(scorer):
    scorer, ivectors = scorer
    for n in [1, 6]:
        scores = scorer.plda.score(ivectors[0], scorer.speaker_ivectors, [n] * NUM_SPEAKERS)
        expected = [
            scorer.plda.LogLikelihoodRatio(x, n, ivectors[0]) for x in scorer.speaker_ivectors
        ]
        np.testing.assert_allclose(scores, expected, rtol=1e-5)


def test_log_likelihood_distance_vectorized(scorer):
    scorer, ivectors = scorer
    ivectors = np.stack([x.numpy() for x in ivectors])
    one, two = ivectors[:-1], ivectors[1:]
    expected = [scorer.plda.log_likelihood_distance(x, y) for x, y in zip(one, two)]
    distances = scorer.plda.log_likelihood_distance_vectorized(one, two)
    np.testing.assert_allclose(distances, expected, rtol=1e-5)
    # scikit-learn calls the metric with two vectors
    distance = scorer.plda.log_likelihood_distance_vectorized(one[0], two[0])
    assert distance == pytest.approx(expected[0], rel=1e-5)
    with pytest.raises(ValueError):
        scorer.plda.log_likelihood_distance_vectorized(one, two[:-1])
    with pytest.raises(ValueError):
        scorer.plda.log_likelihood_distance_vectorized(one[:, :-1], two[:, :-1])
