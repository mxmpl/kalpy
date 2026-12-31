# Fix PLDA scoring and speaker classification

- `PldaScorer.classify_speaker` ignored its input when given a numpy array: it returned the same speaker for every utterance, without any error. It also raised an exception without `num_speaker_examples`.
- `Plda.log_likelihood_distance_vectorized` wrote doubles in an array of floats, past its end, and segfaulted when used as a scikit-learn metric. It now also accepts two vectors, which is how scikit-learn calls a metric, and checks the shapes.
- `Plda.score` swapped the enrolled and the test ivectors. The likelihood ratio is not symmetric when there is more than one enrollment utterance. It now gives the same scores as `classify_utterance`.

### Impact on MFA

- PLDA speaker classification and clustering with the PLDA metric, in `mfa diarize`, were unusable and should now work: MFA gives numpy arrays to `classify_speaker`, and the metric to scikit-learn.
- With the `multilingual_mfa` model on 40 speakers of LibriSpeech dev-clean, the accuracy of `classify_speaker` goes from 2.5% (always the first speaker) to 97%.
- MFA doesn't call `score`. For other users, scores with several enrollment utterances change.
- The PLDA models themselves don't change.
