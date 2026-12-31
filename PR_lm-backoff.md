# Fix the language model backoff in decoding graphs

The decoding graph only accepted the sequences of words whose n-grams are all listed in the ARPA file. `mfa transcribe` could not output anything else, whatever the audio.

In `G.fst`, the arcs that back off to a lower order are labelled `#0`. To go through them, the lexicon needs `#0` self-loops. Kaldi adds them to `L_disambig.fst` (`fstaddselfloops`), but `DecodeGraphCompiler` didn't, so the composition removed all the backoff arcs. It now adds them with `AddSelfLoops`, which was already bound.

### Impact on MFA

Transcripts of `mfa transcribe` change, and should be much better. On 120 utterances of LibriSpeech dev-clean (20 speakers), with the `english_us_arpa` model and a trigram language model estimated on the transcripts of train-clean-100 and train-clean-360:

| | WER |
|---|---|
| Before | 80.0% |
| After | 18.2% |

- The difference depends on the language model. This one is heavily pruned for the first pass (28k bigrams, 4k trigrams), and relies a lot on backoff.
- The per-speaker language models of transcript verification are not affected: MFA gives their FST directly instead of an ARPA file, and its backoff arcs are epsilons.
- Decoding is slower, since the graph accepts more sequences: about 7 minutes instead of 5 for the whole command above.
- `mfa align` and training don't use these graphs. No model has to be retrained, but graphs that were already compiled (`HCLG.fst`) have to be compiled again.
- Scales tuned with the previous graphs should be tuned again.

### Tests

`test_lm_backoff` checks that the graph accepts sequences of words with and without n-grams in the language model.
