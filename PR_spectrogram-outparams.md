# Bind Spectrogram, return dropped outputs of GMM and LVTLN bindings

A few additions and fixes to the feature, GMM and LVTLN bindings.
The tests use the numpy constructors of the lifetimes PR.
Best reviewed commit by commit.

### Features

- Bind `Spectrogram` and `SpectrogramOptions`, with the same interface as `Mfcc`, `Fbank` and `Plp`.
- `compute` takes an optional `vtln_warp` (default `1.0`, as before) for all of them. It was hardcoded.
- Bind `WindowShift`, `WindowSize` and `PaddedWindowSize` of `FrameExtractionOptions`.
- `MelBanksOptions()` works without argument, with Kaldi's default of 25 bins.

### GMM and LVTLN

Some Kaldi methods return results through pointers to ints, floats or `std::vector`. pybind11 passes them a copy, so these results never reach Python.
This PR adds methods that return them. The existing `GaussianSelectionPreselect` and `ComputeTransform` are unchanged.

- `gaussian_selection_preselect` of `DiagGmm` and `FullGmm` returns `(output, loglike)`. `GaussianSelectionPreselect` only returns the log-likelihood. The indices can be in any order: they are sorted and deduplicated first, since Kaldi's `DiagGmm` can mistake unsorted or repeated indices for a contiguous range and use the wrong gaussians.
- `LinearVtln.compute_transform` returns `(Ws, class_idx, logdet_out, objf_impr, count)`. `ComputeTransform` only fills `Ws`.

They raise a `ValueError` on wrong dimensions, on empty or out-of-range preselected gaussians, and on an uninitialized `LinearVtln`.

Other fixes:

- `Split` and `Merge` of `DiagGmm` and `FullGmm` return `history`, which was filled in a copy, and can be called without it. Its default was `NULL`, which pybind11 stores as the integer 0 and then can't convert to a vector, so omitting it raised a `TypeError`. They used to return `None`.
- `GmmUpdateFlags` can be combined with `|` and `&`.
