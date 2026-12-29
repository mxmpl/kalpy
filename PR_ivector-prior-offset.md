# Remove the prior offset from extracted ivectors

In Kaldi, the prior of the ivectors is not centered on zero but on `PriorOffset()` (100 when the extractor is initialized), along the first dimension. `ivector-extract` subtracts it from its output. `ivector_extract` didn't, so the first dimension was shifted by about 100.

### Impact on MFA

The offset dominates the norm of the ivector. MFA normalizes the length first and then subtracts the mean, so the shift itself is mostly gone, but so is most of the information of the first dimension, and the length normalization has nearly no effect.

- Ivectors, and all that is computed from them (speaker ivectors, clustering, PLDA), change.
- The UBM and the ivector extractor don't change: their training doesn't use `ivector_extract`.
- A PLDA model is trained on extracted ivectors, and is saved with the ivector extractor. Those of the existing models were trained with the offset, and don't match the new ivectors: **the PLDA should be estimated again**.
- Ivectors already stored in a database or an archive should not be mixed with new ones.

### Tests

The output is compared to `ivector-extract` when Kaldi's command line tools are available.
