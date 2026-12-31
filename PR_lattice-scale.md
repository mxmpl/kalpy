# Store decoded lattices without acoustic scaling

Kaldi decodes with scaled acoustic costs, and divides them by the scale before writing the lattice (`gmm-latgen-faster` scales by `1.0 / acoustic_scale`). `GmmDecoder` multiplied by the scale a second time instead, so with `acoustic_scale=0.1` the acoustic costs of the lattices were 100 times too small.

Everything that reads these lattices applies the scale again, and so relied mostly on the graph and language model costs. In `mfa transcribe`, this is limited to the first steps: the rescoring after fMLLR replaces the acoustic costs by unscaled ones.

### Impact on MFA

- `mfa transcribe`: some transcripts change, since the fMLLR transforms are estimated from the lattices, but not the accuracy. On 120 utterances of LibriSpeech dev-clean, with the `english_us_arpa` model, a trigram language model and the fix of the language model backoff (`pr/lm-backoff`), 25 transcripts change and the WER stays at 18.2%.
- Transcripts read directly from the lattices of `GmmDecoder`, without rescoring, can change more.
- The alignment and likelihood returned by `decode_utterance` come from the decoder itself, and don't change.
- Training and `mfa align` don't use these lattices. No model has to be retrained.
- Scales or language model weights tuned on the previous lattices should be tuned again.

### Tests

`test_lattice_scale` checks that the acoustic cost of the best path in the archive is the one given by the model.
