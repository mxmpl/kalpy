import shutil
import subprocess

import numpy as np
import pytest

from _kalpy.gmm import DiagGmm, FullGmm
from _kalpy.ivector import IvectorExtractor, IvectorExtractorOptions, ivector_extract
from _kalpy.matrix import FloatMatrix
from _kalpy.util import BaseFloatMatrixWriter
from kalpy.utils import generate_write_specifier, write_kaldi_object


@pytest.fixture(scope="module")
def extractor():
    """UBM, ivector extractor, and features of two utterances"""
    rng = np.random.default_rng(1)
    feats = []
    for _ in range(2):
        matrix = FloatMatrix()
        matrix.from_numpy(rng.normal(size=(300, 4)).astype(np.float32))
        feats.append(matrix)
    gmm = DiagGmm(4, 4)
    gmm.init_from_random_frames(feats[0])
    full_gmm = FullGmm()
    full_gmm.CopyFromDiagGmm(gmm)
    options = IvectorExtractorOptions()
    options.ivector_dim = 6
    options.use_weights = False
    return gmm, IvectorExtractor(options, full_gmm), feats


def test_ivector_extract_removes_prior_offset(extractor):
    gmm, ivector_extractor, feats = extractor
    assert ivector_extractor.PriorOffset() == 100
    for matrix in feats:
        ivector = ivector_extract(gmm, ivector_extractor, matrix)
        assert abs(ivector.numpy()[0]) < 50


@pytest.mark.skipif(
    shutil.which("ivector-extract") is None, reason="Kaldi's command line tools are not on PATH"
)
def test_ivector_extract_matches_kaldi(extractor, tmp_path):
    gmm, ivector_extractor, feats = extractor
    write_kaldi_object(gmm, tmp_path / "final.dubm")
    write_kaldi_object(ivector_extractor, tmp_path / "final.ie")
    writer = BaseFloatMatrixWriter(generate_write_specifier(tmp_path / "feats.ark"))
    for i, matrix in enumerate(feats):
        writer.Write(str(i), matrix)
    writer.Close()
    posteriors = subprocess.run(
        ["gmm-global-get-post", "--n=50", "--min-post=0", "final.dubm", "ark:feats.ark", "ark:-"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    output = subprocess.run(
        ["ivector-extract", "final.ie", "ark:feats.ark", "ark:-", "ark,t:-"],
        cwd=tmp_path,
        input=posteriors.stdout,
        check=True,
        capture_output=True,
    ).stdout.decode()
    for line, matrix in zip(output.splitlines(), feats, strict=True):
        expected = [float(x) for x in line.split("[")[1].rstrip(" ]").split()]
        ivector = ivector_extract(gmm, ivector_extractor, matrix)
        np.testing.assert_allclose(ivector.numpy(), expected, atol=1e-3)
