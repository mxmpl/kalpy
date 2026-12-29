# Store decoded lattices without acoustic scaling

Kaldi decodes with scaled acoustic costs, and divides them by the scale before writing the lattice (`gmm-latgen-faster` scales by `1.0 / acoustic_scale`). `GmmDecoder` multiplied by the scale a second time instead, so with `acoustic_scale=0.1` the acoustic costs of the lattices were 100 times too small.

Everything that reads the lattices applies the scale again, and so relied mostly on the graph and language model costs.

### Impact on MFA

- `mfa transcribe`: the transcripts are the best paths of the stored lattices (`TranscriptionArchive`), so they can change, with or without LM rescoring. So can the fMLLR transforms estimated from the lattices. The difference depends on the language model: on the small one of the tests, the transcript is the same.
- The alignment and likelihood returned by `decode_utterance` come from the decoder itself, and don't change.
- Training and `mfa align` don't use these lattices. No model has to be retrained.
- Scales or language model weights tuned on the previous lattices should be tuned again.

### Tests

`test_lattice_scale` checks that the acoustic cost of the best path in the archive is the one given by the model.
