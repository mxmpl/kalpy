# Fix fine tuning offsets, lexicon costs and boundary evaluation

Python fixes that change alignment, decoding or evaluation results. Each one is independent, I can split them if you prefer.

| Fix | Impact on MFA |
|---|---|
| **Lexicon with disambiguation symbols**: the cost of not having silence after a word was also on the arc of the disambiguation symbol. It was counted twice without silence, and added to the cost of silence. `compute_disambiguation_symbols` gives a symbol to every pronunciation, so this affected every word. | `mfa transcribe`, transcript verification and the transcription test of `mfa validate`. It acted as a word insertion penalty of `-log(1 - silence_after_probability)`, 0.69 by default. The accuracy doesn't change much: on 120 utterances of LibriSpeech dev-clean, with the fix of the language model backoff (`pr/lm-backoff`), 25 transcripts change and the WER goes from 18.2% to 18.4%, within noise. `mfa align` and training use lexicons without disambiguation symbols, and don't change. |
| **Fine tuning**: the features were read at the position of the boundary relative to the utterance, not to the file, and always from the first channel. | `--fine_tune` boundaries change for all the utterances that don't start at 0, or that are not on the first channel. |
| **`naive_boundary_f1`**: only late boundaries were counted as errors, early ones were always correct. F1 is now 0 instead of a `ZeroDivisionError` without any correct boundary. | Reported precision, recall and F1 decrease. Not comparable with previous values. |
| **`AcousticModel.lexicon_compiler`**: `position_dependent_phones` is read from the `dictionaries` section of the metadata, where MFA writes it. | Only for models with position dependent phones, where the lexicon is built from the acoustic model. |
| **`GmmAligner.align_utterance`**: `boost_silence` is undone even if the alignment raises an exception. | Only after such an error, for utterances with their own `boost_silence`: the next ones kept the boost. |
| **`compute_mfccs`** with a numpy array: normalized audio is detected from its absolute maximum, including exactly 1.0, and integer arrays are not rescaled. | None, MFA gives `Segment` objects. |
| **`Segment.load_audio`** with `end` but no `begin` read the whole file. | None, MFA always gives `begin`. |

No acoustic model has to be retrained.
