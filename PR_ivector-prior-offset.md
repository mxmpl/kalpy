# Remove the prior offset from extracted ivectors

In Kaldi, the prior of the ivectors is not centered on zero but on `PriorOffset()` (100 when the extractor is initialized, 51.8 in the published `multilingual_mfa` model), along the first dimension. `ivector-extract` subtracts it from its output. `ivector_extract` didn't, so the first dimension was shifted by that offset.

### Impact on MFA

Small. MFA normalizes the length, subtracts the mean and normalizes again, so the shift was already mostly gone, along with most of the information of the first dimension.

I compared both versions with the `multilingual_mfa` model on LibriSpeech dev-clean (40 speakers, 5 enrollment and 15 test utterances each), with the same processing as MFA:

- The cosine similarity between the ivectors that MFA stores, before and after this PR, is 0.997 on average.
- Speaker classification accuracy changes by less than 1 point, in either direction: with the published PLDA, from 96.8% to 96.7% (after MFA's adaptation of the PLDA to the corpus).

What changes:

- Ivectors, and all that is computed from them (speaker ivectors, clustering, PLDA), change slightly.
- The UBM and the ivector extractor don't change: their training doesn't use `ivector_extract`.
- Existing models can be kept. The `multilingual_mfa` model comes from MFA 2.1, and its speaker ivectors don't have the offset: its PLDA matches the new ivectors. With a PLDA trained on ivectors that have the offset, accuracy also changed by less than 1 point.
- Raw ivectors already stored in a database or an archive should not be mixed with new ones.

### Tests

The output is compared to `ivector-extract` when Kaldi's command line tools are available.
