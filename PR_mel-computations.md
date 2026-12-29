# Bind mel-computations.h

`MelBanksOptions` was already bound, but not `MelBanks` itself, nor the functions around it.
This PR binds Kaldi's `feat/mel-computations.h` in `_kalpy.feat`. It only adds bindings, nothing existing changes.

- `MelBanks`: the constructors, `Compute`, `NumBins`, `GetCenterFreqs`, `GetBins`, and the static methods `MelScale`, `InverseMelScale`, `VtlnWarpFreq` and `VtlnWarpMelFreq`. `GetCenterFreqs` and `GetBins` return copies.
- `GetEqualLoudnessVector`, `ComputeLifterCoeffs` and `ComputeLpc` fill their output argument, as in Kaldi.
- `lpc2cepstrum` returns the cepstrum as a new vector. `Lpc2Cepstrum` works on raw pointers, hence the different name.

### Errors

Kaldi checks many of its arguments with `KALDI_ASSERT`, which aborts the Python process.
The bindings check them first and raise a `ValueError`:

- `MelBanks`: odd or zero padded window size, and empty mel bins (`num_bins` too large). To find the empty bins, `check_mel_banks` follows the same steps as Kaldi's constructor.
- `VtlnWarpFreq` and `VtlnWarpMelFreq`: VTLN cutoffs outside of the frequency range.
- `Compute`, `ComputeLpc` and `lpc2cepstrum`: wrong dimensions.

Where Kaldi already raises an error (fewer than 3 bins, bad `low_freq`/`high_freq` or VTLN options), it is left as is and is a `RuntimeError` in Python.

### Tests

`tests/test_mel_computations.py` compares against closed-form results. It also recomputes the filterbanks from numpy power spectra with `MelBanks`, and checks that they match `Fbank`.
