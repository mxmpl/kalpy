"""Tests of the bindings of Kaldi's feature-extraction building blocks

Checked against closed-form results, and against the feature computers
built on top of them (Mfcc, Fbank, Plp).
"""

import pickle

import numpy as np
import pytest

from _kalpy import feat
from _kalpy.matrix import FloatMatrix, FloatVector


@pytest.fixture(scope="module")
def wave():
    """One second of noise at 16 kHz, on the int16 scale"""
    rng = np.random.default_rng(0)
    return FloatVector(np.round(1000 * rng.standard_normal(16000)))


def frame_options(**fields):
    opts = feat.FrameExtractionOptions()
    opts.dither = 0
    for name, value in fields.items():
        setattr(opts, name, value)
    return opts


def test_frame_extraction_options():
    opts = frame_options()
    assert opts.WindowSize() == 400
    assert opts.WindowShift() == 160
    assert opts.PaddedWindowSize() == 512
    opts.round_to_power_of_two = False
    assert opts.PaddedWindowSize() == 400


def test_mel_banks_options():
    assert feat.MelBanksOptions().num_bins == 25
    assert feat.MelBanksOptions(10).num_bins == 10
    assert feat.MelBanksOptions(num_bins=10).num_bins == 10


def test_compute_vtln_warp(wave):
    opts = feat.MfccOptions()
    opts.frame_opts.dither = 0
    mfcc = feat.Mfcc(opts)

    unwarped = mfcc.compute(wave)
    assert np.array_equal(unwarped.numpy(), mfcc.compute(wave, 1.0).numpy())
    assert np.array_equal(unwarped.numpy(), mfcc.compute(wave.numpy()).numpy())

    warped = mfcc.compute(wave, vtln_warp=0.9)
    assert not np.allclose(warped.numpy(), unwarped.numpy())
    expected = FloatMatrix()
    mfcc.ComputeFeatures(wave, 16000, 0.9, expected)
    assert np.array_equal(warped.numpy(), expected.numpy())
    assert np.array_equal(mfcc.compute(wave.numpy(), 0.9).numpy(), expected.numpy())


def test_spectrogram_options():
    opts = feat.SpectrogramOptions()
    assert opts.energy_floor == 0
    assert opts.raw_energy
    assert not opts.return_raw_fft

    opts.energy_floor = 2.0
    opts.raw_energy = False
    opts.frame_opts.frame_length_ms = 20
    copy = pickle.loads(pickle.dumps(opts))
    assert copy.energy_floor == 2.0
    assert not copy.raw_energy
    assert copy.frame_opts.frame_length_ms == 20


def test_spectrogram_power(wave):
    # rectangular window, no preemphasis and no DC offset removal: each frame
    # is the log power spectrum of the zero-padded signal, but the first
    # coefficient which is the log-energy
    opts = feat.SpectrogramOptions()
    opts.frame_opts = frame_options(
        window_type="rectangular", preemph_coeff=0, remove_dc_offset=False
    )
    spectrogram = feat.Spectrogram(opts)
    assert spectrogram.Dim() == 257

    output = FloatMatrix()
    spectrogram.ComputeFeatures(wave, 16000, 1.0, output)
    output = output.numpy()
    assert output.shape == (98, 257)

    signal = wave.numpy().astype(np.float64)
    for r in (0, 1, 50, 97):
        frame = signal[160 * r : 160 * r + 400]
        power = np.abs(np.fft.rfft(frame, 512)) ** 2
        assert output[r, 0] == pytest.approx(np.log(np.dot(frame, frame)), rel=1e-5)
        assert output[r, 1:] == pytest.approx(np.log(power[1:]), abs=1e-3)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"raw_energy": False},
        {"energy_floor": np.exp(15)},
        {"snip_edges": False, "window_type": "hanning"},
        {"round_to_power_of_two": False, "frame_length_ms": 20},
    ],
)
def test_spectrogram_energy(wave, options):
    # the first coefficient is the energy Kaldi's MFCC computes
    spectrogram_opts = feat.SpectrogramOptions()
    mfcc_opts = feat.MfccOptions()
    mfcc_opts.use_energy = True
    for opts in (spectrogram_opts, mfcc_opts):
        opts.frame_opts.dither = 0
        for name, value in options.items():
            if hasattr(opts, name):
                setattr(opts, name, value)
            else:
                setattr(opts.frame_opts, name, value)

    spectrogram = feat.Spectrogram(spectrogram_opts).compute(wave).numpy()
    mfcc = feat.Mfcc(mfcc_opts).compute(wave).numpy()
    assert spectrogram.shape[0] == mfcc.shape[0]
    assert spectrogram[:, 0] == pytest.approx(mfcc[:, 0], rel=1e-5)


def test_spectrogram_computer(wave):
    opts = feat.SpectrogramOptions()
    opts.frame_opts.dither = 0
    output = FloatMatrix()

    with pytest.raises(RuntimeError, match="(?i)sample frequency mismatch"):
        feat.Spectrogram(opts).ComputeFeatures(wave, 8000, 1.0, output)

    feat.Spectrogram(opts).ComputeFeatures(FloatVector(np.ones(10)), 16000, 1.0, output)
    assert output.numpy().shape == (0, 0)

    opts.return_raw_fft = True
    spectrogram = feat.Spectrogram(opts)
    assert spectrogram.Dim() == 512
    spectrogram.ComputeFeatures(wave, 16000, 1.0, output)
    assert output.numpy().shape == (98, 512)
