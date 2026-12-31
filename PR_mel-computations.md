# Bind mel-computations.h

`MelBanksOptions` was already bound, but not `MelBanks` itself, nor the functions around it.
This PR binds Kaldi's `feat/mel-computations.h` in `_kalpy.feat`. It only adds bindings, nothing existing changes.

- `MelBanks`: the constructors, `Compute`, `NumBins`, `GetCenterFreqs`, `GetBins`, and the static methods `MelScale`, `InverseMelScale`, `VtlnWarpFreq` and `VtlnWarpMelFreq`. `GetCenterFreqs` and `GetBins` return copies.
- `GetEqualLoudnessVector`, `ComputeLifterCoeffs` and `ComputeLpc` fill their output argument, as in Kaldi.
- `lpc2cepstrum` returns the cepstrum as a new vector. It is in lowercase like `compute_deltas` or `splice_frames`, which also return their result.

`Lpc2Cepstrum` and `Durbin` work on raw pointers and are not bound as is: use `lpc2cepstrum` and `ComputeLpc`.

### Errors

`Compute`, `ComputeLpc` and `lpc2cepstrum` raise a `ValueError` on wrong dimensions.
Kaldi only checks dimensions with `KALDI_ASSERT`, if at all. It is compiled out of release builds such as conda-forge's, where wrong dimensions would access memory out of bounds.

The other arguments are not checked by the bindings. Errors raised by Kaldi itself (fewer than 3 bins, bad `low_freq`/`high_freq` or VTLN options) are a `RuntimeError` in Python. As with `Fbank` or `Mfcc`, a `num_bins` too large for the window size is not detected in release builds.

### Tests

`tests/test_mel_computations.py` compares against closed-form results. It also recomputes the filterbanks from numpy power spectra with `MelBanks`, and checks that they match `Fbank`.
