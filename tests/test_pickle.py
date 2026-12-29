import pickle

import pytest

from _kalpy.fstext import TableComposeOptions
from _kalpy.ivector import IvectorExtractorOptions, LogisticRegressionConfig


@pytest.mark.parametrize(
    "cls, values",
    [
        (IvectorExtractorOptions, {"ivector_dim": 7, "num_iters": 3, "use_weights": False}),
        (
            LogisticRegressionConfig,
            {"max_steps": 5, "mix_up": 2, "normalizer": 0.5, "power": 0.25},
        ),
        (TableComposeOptions, {"connect": False}),
    ],
)
def test_pickle_options(cls, values):
    options = cls()
    for name, value in values.items():
        setattr(options, name, value)
    loaded = pickle.loads(pickle.dumps(options))
    assert {name: getattr(loaded, name) for name in values} == values
