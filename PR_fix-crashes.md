# Fix statistics export, per-utterance fMLLR and options pickling

Fixes for code that raised an exception or read out of bounds. None changes a result that was correct.

- `export_stats` and `export_transform` of the statistics accumulators (GMM, two features, tree, LDA, MLLT) called `ko.Steam()`. LDA and MLLT also didn't close the file.
- `FmllrComputer` without `spk2utt` (one transform per utterance) passed the wrong arguments. The lock is also released if the estimation fails.
- `TreeStatsAccumulator` stored `phone_map` in `ci_phones`, and passed `None` when there are no context independent phones.
- `select_voiced_frames` raises a `ValueError` when the features and the VAD don't have the same number of frames. It read out of bounds.
- `IvectorExtractorOptions` and `TableComposeOptions` could not be unpickled, and `LogisticRegressionConfig` restored `power` with the value of `normalizer`.

### Impact on MFA

None expected on results or models. MFA uses `accumulate_stats` rather than `export_stats`, always gives `spk2utt`, and doesn't use `phone_map`.
