import pytest

pytest.importorskip(
    "pynini",
    reason="pynini is an optional dependency and has no wheels outside Linux x86_64",
)

import pynini

from kalpy.fstext.lexicon import LexiconCompiler


def test_disambiguation_cost(tmp_path):
    """Disambiguation symbols don't change the probability of a word sequence"""
    dictionary_path = tmp_path.joinpath("test.dict")
    # "word" is nearly always followed by silence
    dictionary_path.write_text("word 1.0 0.95 1.0 1.0 a b\n")
    costs = []
    for disambiguation in [False, True]:
        lexicon = LexiconCompiler(disambiguation=disambiguation)
        lexicon.load_pronunciations(dictionary_path)
        text = pynini.accep("word word word", token_type=lexicon.word_table)
        composed = pynini.compose(lexicon.fst, text)
        distance = pynini.shortestdistance(composed, reverse=True)
        costs.append(float(distance[composed.start()]))
    assert costs[1] == pytest.approx(costs[0], abs=1e-4)
