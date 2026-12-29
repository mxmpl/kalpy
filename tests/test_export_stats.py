import numpy as np
import pytest

from _kalpy.transform import LdaEstimate
from _kalpy.util import Input, Int32VectorWriter
from kalpy.data import KaldiMapping, Segment
from kalpy.feat.data import FeatureArchive
from kalpy.feat.fmllr import FmllrComputer
from kalpy.feat.lda import LdaStatsAccumulator, MlltStatsAccumulator
from kalpy.feat.mfcc import MfccComputer
from kalpy.gmm.data import AlignmentArchive
from kalpy.gmm.train import GmmStatsAccumulator, TreeStatsAccumulator, TwoFeatsStatsAccumulator
from kalpy.utils import generate_write_specifier


@pytest.fixture
def archives(tmp_path, wav_path):
    """Features of the start of a file, and an alignment that stays in one transition"""
    feature_path = tmp_path.joinpath("feats.ark")
    MfccComputer(use_energy=False).export_feats(
        feature_path, [("1-1", Segment(wav_path, 0.0, 1.0))]
    )
    num_frames = next(iter(FeatureArchive(feature_path, deltas=True)))[1].NumRows()
    alignment_path = tmp_path.joinpath("ali.ark")
    writer = Int32VectorWriter(generate_write_specifier(alignment_path))
    writer.Write("1-1", [1] * num_frames)
    writer.Close()
    return FeatureArchive(feature_path, deltas=True), AlignmentArchive(alignment_path)


@pytest.mark.parametrize("accumulator_class", [GmmStatsAccumulator, TreeStatsAccumulator])
def test_export_stats(accumulator_class, archives, mono_model_path, tmp_path):
    path = tmp_path.joinpath("stats")
    accumulator_class(mono_model_path).export_stats(path, *archives)
    assert path.stat().st_size > 0


def test_export_two_feats_stats(archives, mono_model_path, tmp_path):
    features, alignments = archives
    path = tmp_path.joinpath("stats")
    TwoFeatsStatsAccumulator(mono_model_path).export_stats(path, features, features, alignments)
    assert path.stat().st_size > 0


def test_export_lda(archives, mono_model_path, tmp_path):
    path = tmp_path.joinpath("lda.acc")
    accumulator = LdaStatsAccumulator(mono_model_path, silence_phones=[])
    accumulator.export_transform(path, *archives)
    stats = LdaEstimate()
    ki = Input()
    ki.Open(str(path), True)
    stats.Read(ki.Stream(), True, False)
    ki.Close()
    assert stats.Dim() == accumulator.lda.Dim() > 0


def test_export_mllt(archives, mono_model_path, tmp_path):
    path = tmp_path.joinpath("mllt.acc")
    MlltStatsAccumulator(mono_model_path, silence_phones=[]).export_stats(path, *archives)
    assert path.stat().st_size > 0


def test_fmllr_per_utterance(archives, mono_model_path):
    """Without spk2utt there is one transform per utterance, same as with one utterance per speaker"""
    options = {"silence_phones": [1], "silence_weight": 1.0, "fmllr_min_count": 10.0}
    feature_archive, alignment_archive = archives
    spk2utt = KaldiMapping(list_mapping=True)
    spk2utt["1-1"] = ["1-1"]
    expected = dict(
        FmllrComputer(mono_model_path, mono_model_path, spk2utt=spk2utt, **options).compute_fmllr(
            feature_archive, alignment_archive
        )
    )
    transforms = dict(
        FmllrComputer(mono_model_path, mono_model_path, **options).compute_fmllr(
            feature_archive, alignment_archive
        )
    )
    assert list(transforms) == ["1-1"]
    trans = transforms["1-1"].numpy()
    np.testing.assert_allclose(trans, expected["1-1"].numpy())
    assert not np.allclose(trans, np.eye(*trans.shape))
