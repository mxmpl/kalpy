# Fix PLDA scoring and speaker classification

- `PldaScorer.classify_speaker` failed on numpy arrays, and without `num_speaker_examples`.
- `Plda.log_likelihood_distance_vectorized` wrote doubles in an array of floats, past its end. It now also accepts two vectors, which is how scikit-learn calls a metric, and checks the shapes.
- `Plda.score` swapped the enrolled and the test ivectors. The likelihood ratio is not symmetric when there is more than one enrollment utterance. It now gives the same scores as `classify_utterance`.

### Impact on MFA

- PLDA speaker classification and clustering with the PLDA metric, in `mfa diarize`, should work: `classify_speaker` is given numpy arrays, and the metric is given to scikit-learn.
- MFA doesn't call `score`. For other users, scores with several enrollment utterances change.
- The PLDA models themselves don't change.
