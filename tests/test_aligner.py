import numpy as np
import pytest
import soundfile

pytest.importorskip(
    "pynini",
    reason="pynini is an optional dependency and has no wheels outside Linux x86_64",
)

from kalpy.aligner import KalpyAligner
from kalpy.data import Segment
from kalpy.models import AcousticModel
from kalpy.utterance import Utterance


def test_aligner_align(
    english_mfa_am_dir,
    mfa_dictionary_path,
    mfa_wav_path,
):
    am = AcousticModel(english_mfa_am_dir)
    lc = am.lexicon_compiler
    lc.load_pronunciations(mfa_dictionary_path)
    aligner = KalpyAligner(am, lc)
    seg = Segment(mfa_wav_path)
    utterance = Utterance(seg, "montreal forced aligner")
    ctm = aligner.align_utterance(utterance)
    assert len(ctm.word_intervals) == 3


def test_aligner_fine_tune(
    english_mfa_am_dir,
    mfa_dictionary_path,
    mfa_wav_path,
):
    am = AcousticModel(english_mfa_am_dir)
    lc = am.lexicon_compiler
    lc.load_pronunciations(mfa_dictionary_path)
    aligner = KalpyAligner(am, lc)
    seg = Segment(mfa_wav_path)
    utterance = Utterance(seg, "montreal forced aligner")
    ctm = aligner.align_utterance(utterance)
    assert len(ctm.word_intervals) == 3
    fine_tuned_ctm = aligner.fine_tune_alignments(utterance)
    assert len(fine_tuned_ctm.word_intervals) == 3
    boundaries = ctm.phone_boundaries
    fine_tuned_boundaries = fine_tuned_ctm.phone_boundaries
    assert len(boundaries) == len(fine_tuned_boundaries)
    for i, b in enumerate(boundaries):
        assert abs(b - fine_tuned_boundaries[i]) < 0.01


def test_aligner_fine_tune_offset(
    english_mfa_am_dir,
    mfa_dictionary_path,
    mfa_wav_path,
    tmp_path,
):
    """Fine tuning doesn't depend on where the utterance is in the file, nor on its channel"""
    am = AcousticModel(english_mfa_am_dir)
    lc = am.lexicon_compiler
    lc.load_pronunciations(mfa_dictionary_path)
    aligner = KalpyAligner(am, lc)

    wave, sample_rate = soundfile.read(mfa_wav_path)
    offset = 2
    stereo = np.random.default_rng(0).normal(0, 0.05, (len(wave) + 3 * sample_rate, 2))
    stereo[offset * sample_rate : offset * sample_rate + len(wave), 1] = wave
    soundfile.write(tmp_path / "mono.wav", wave, sample_rate)
    soundfile.write(tmp_path / "stereo.wav", stereo, sample_rate)
    duration = len(wave) / sample_rate

    boundaries = []
    for segment in (
        Segment(tmp_path / "mono.wav", 0.0, duration),
        Segment(tmp_path / "stereo.wav", offset, offset + duration, channel=1),
    ):
        ctm = aligner.fine_tune_alignments(Utterance(segment, "montreal forced aligner"))
        boundaries.append(np.array(ctm.phone_boundaries) - segment.begin)
    # boundaries are rounded to the millisecond
    assert boundaries[0] == pytest.approx(boundaries[1], abs=0.0015)
