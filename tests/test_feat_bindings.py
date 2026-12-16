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
    opts.frame_opts = frame_options(window_type="rectangular", preemph_coeff=0, remove_dc_offset=False)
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


def test_mel_banks():
    frame_opts = frame_options()
    opts = feat.MelBanksOptions(23)
    opts.low_freq = 20
    banks = feat.MelBanks(opts, frame_opts, 1.0)
    assert banks.NumBins() == 23
    centers = banks.GetCenterFreqs().numpy()
    assert np.all(np.diff(centers) > 0)
    assert len(banks.GetBins()) == 23
    assert feat.MelBanks(banks).NumBins() == 23

    assert feat.MelBanks.MelScale(1000.0) == pytest.approx(1127 * np.log(1 + 1000 / 700))
    assert feat.MelBanks.InverseMelScale(feat.MelBanks.MelScale(1000.0)) == pytest.approx(1000.0)

    warped = feat.MelBanks(opts, frame_opts, 0.9).GetCenterFreqs().numpy()
    assert not np.allclose(warped, centers)
    assert feat.MelBanks.VtlnWarpFreq(100, 7500, 20, 8000, 0.9, 10000) == 10000
    assert feat.MelBanks.VtlnWarpFreq(100, 7500, 20, 8000, 0.9, 1000) == pytest.approx(1000 / 0.9)
    with pytest.raises(ValueError, match="cutoffs"):
        feat.MelBanks.VtlnWarpFreq(10, 7500, 20, 8000, 0.9, 1000)
    with pytest.raises(ValueError, match="cutoffs"):
        feat.MelBanks.VtlnWarpMelFreq(100, 9000, 20, 8000, 0.9, 1000)

    with pytest.raises(ValueError, match="dimension"):
        banks.Compute(FloatVector(257), FloatVector(3))
    with pytest.raises(ValueError, match="too small"):
        banks.Compute(FloatVector(10), FloatVector(23))

    # htk mode floors the energies at 1
    opts.htk_mode = True
    out = FloatVector(23)
    feat.MelBanks(opts, frame_opts, 1.0).Compute(FloatVector(257), out)
    assert np.all(out.numpy() == 1)
    opts.htk_mode = False

    with pytest.raises(RuntimeError, match="at least 3 mel bins"):
        feat.MelBanks(feat.MelBanksOptions(2), frame_opts, 1.0)
    with pytest.raises(ValueError, match="num_bins too large"):
        feat.MelBanks(feat.MelBanksOptions(200), frame_opts, 1.0)
    with pytest.raises(ValueError, match="padded window size"):
        feat.MelBanks(opts, frame_options(samp_freq=1000, frame_length_ms=5, round_to_power_of_two=False), 1.0)

    opts.high_freq = 9000
    with pytest.raises(RuntimeError, match="low-freq"):
        feat.MelBanks(opts, frame_opts, 1.0)
    opts.high_freq = 0

    opts.vtln_low = 10
    with pytest.raises(RuntimeError, match="vtln-low"):
        feat.MelBanks(opts, frame_opts, 0.9)


def test_mel_banks_fbank(wave):
    # the spectrogram projected on the mel banks gives Kaldi's filterbanks
    spectrogram_opts = feat.SpectrogramOptions()
    spectrogram_opts.frame_opts.dither = 0
    spectrogram = feat.Spectrogram(spectrogram_opts).compute(wave).numpy()

    fbank_opts = feat.FbankOptions()
    fbank_opts.frame_opts.dither = 0
    fbank = feat.Fbank(fbank_opts).compute(wave).numpy()

    banks = feat.MelBanks(fbank_opts.mel_opts, fbank_opts.frame_opts, 1.0)
    out = FloatVector(banks.NumBins())
    for frame, expected in zip(np.exp(spectrogram), fbank, strict=True):
        frame[0] = 0  # the energy, the DC bin has no weight in any mel bank
        banks.Compute(FloatVector(frame), out)
        assert np.log(out.numpy()) == pytest.approx(expected, rel=1e-4, abs=1e-4)


def test_equal_loudness():
    banks = feat.MelBanks(feat.MelBanksOptions(23), frame_options(), 1.0)
    weights = FloatVector()
    feat.GetEqualLoudnessVector(banks, weights)
    fsq = banks.GetCenterFreqs().numpy().astype(np.float64) ** 2
    fsub = fsq / (fsq + 1.6e5)
    assert weights.numpy() == pytest.approx(fsub * fsub * (fsq + 1.44e6) / (fsq + 9.61e6), rel=1e-5)


def test_lpc():
    # an AR(2) process x[n] = 1.3 x[n-1] - 0.6 x[n-2] + e[n]
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(100000)
    signal = np.zeros_like(noise)
    for n in range(2, len(signal)):
        signal[n] = 1.3 * signal[n - 1] - 0.6 * signal[n - 2] + noise[n]
    autocorr = [np.dot(signal[: len(signal) - k], signal[k:]) / len(signal) for k in range(3)]

    lpc = FloatVector(2)
    residual_log_energy = feat.ComputeLpc(FloatVector(autocorr), lpc)
    # Kaldi's sign convention: A(z) = 1 + sum_k lpc[k] z^-(k+1)
    assert lpc.numpy() == pytest.approx([-1.3, 0.6], abs=0.02)
    assert residual_log_energy == pytest.approx(0, abs=0.02)  # log of the unit noise variance

    with pytest.raises(ValueError, match="expected 2"):
        feat.ComputeLpc(FloatVector(autocorr), FloatVector(3))
    with pytest.raises(ValueError, match="empty"):
        feat.ComputeLpc(FloatVector(), FloatVector())

    # the cepstrum of 1 / (1 - a z^-1) is c_n = a^n / n
    cepstrum = feat.lpc2cepstrum(5, FloatVector([-0.5, 0, 0, 0, 0])).numpy()
    assert cepstrum == pytest.approx([0.5**n / n for n in range(1, 6)])
    with pytest.raises(ValueError, match="at least"):
        feat.lpc2cepstrum(5, FloatVector(3))

    coeffs = FloatVector(3)
    feat.ComputeLifterCoeffs(22, coeffs)
    assert coeffs.numpy() == pytest.approx(1 + 11 * np.sin(np.pi * np.arange(3) / 22))
