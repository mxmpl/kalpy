import json

import pytest

pytest.importorskip(
    "pynini",
    reason="pynini is an optional dependency and has no wheels outside Linux x86_64",
)

from kalpy.models import AcousticModel


@pytest.mark.parametrize(
    "meta, expected",
    [
        ({"dictionaries": {"position_dependent_phones": True}}, True),
        ({"dictionaries": {"position_dependent_phones": False}}, False),
        ({"position_dependent_phones": True}, True),
        ({}, False),
    ],
)
def test_lexicon_compiler_position_dependent_phones(tmp_path, meta, expected):
    """MFA stores the flag in the "dictionaries" section of the metadata"""
    meta = {"version": "3.0.0", "features": {}, "phones": ["a", "b"], **meta}
    tmp_path.joinpath("meta.json").write_text(json.dumps(meta))
    model = AcousticModel(tmp_path, validate=False)
    assert model.lexicon_compiler.position_dependent_phones is expected
