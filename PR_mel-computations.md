# Bind mel-computations.h

`MelBanksOptions` was already bound, but not `MelBanks` itself, nor the functions around it.
This PR binds Kaldi's `feat/mel-computations.h` in `_kalpy.feat`. It only adds bindings, nothing existing changes.

- `MelBanks`: the constructors, `Compute`, `NumBins`, `GetCenterFreqs`, `GetBins`, and the static methods `MelScale`, `InverseMelScale`, `VtlnWarpFreq` and `VtlnWarpMelFreq`. `GetCenterFreqs` and `GetBins` return copies.
- `GetEqualLoudnessVector`, `ComputeLifterCoeffs` and `ComputeLpc` fill their output argument, as in Kaldi.
- `lpc2cepstrum` returns the cepstrum as a new vector. It is in lowercase like `compute_deltas` or `splice_frames`, which also return their result.

`Lpc2Cepstrum` and `Durbin` work on raw pointers and are not bound as is: use `lpc2cepstrum` and `ComputeLpc`.

### Errors

Kaldi checks many arguments only with `KALDI_ASSERT`, which is compiled out of release builds (conda-forge's and the wheels').
The bindings raise a `ValueError` instead of accessing memory out of bounds or silently giving wrong results:

- `MelBanks`: window too small, and empty mel bins (`num_bins` too large).
- `Compute`, `ComputeLpc` and `lpc2cepstrum`: wrong dimensions.

Errors raised by Kaldi itself (fewer than 3 bins, bad `low_freq`/`high_freq` or VTLN options) are a `RuntimeError` in Python.

### Tests

`tests/test_mel_computations.py` compares against closed-form results. It also recomputes the filterbanks from numpy power spectra with `MelBanks`, and checks that they match `Fbank`.
