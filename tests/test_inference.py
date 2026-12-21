"""Regression checks for the example pair and the public model loader."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from retargetingface import RetargetingFace
from retargetingface.models import DIMENSIONS
from retargetingface.weights import download

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("RETARGETINGFACE_WEIGHTS", ROOT / "weights"))


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = RetargetingFace(WEIGHTS)
        cls.residual = np.load(ROOT / "examples/residual.npy", allow_pickle=False)

    def test_reference_controls(self) -> None:
        code = self.model.encode_residual(self.residual)
        self.assertEqual(tuple(code.shape), (1, 128))
        torch.testing.assert_close(torch.linalg.vector_norm(code, dim=1), torch.ones(1))
        with np.load(ROOT / "tests/expected.npz", allow_pickle=False) as expected:
            for target, width in DIMENSIONS.items():
                with self.subTest(target=target):
                    result = self.model.predict(code, target).numpy()
                    self.assertEqual(result.shape, (1, width))
                    np.testing.assert_allclose(
                        result, expected[target], atol=1e-5, rtol=1e-5
                    )

    def test_batches_and_native_bounds(self) -> None:
        batch = np.repeat(self.residual, 3, axis=0)
        for name, bound in (("arkit", 1), ("mhr", 2), ("flame", 1)):
            with self.subTest(target=name):
                result = self.model.infer_residual(batch, name)
                single = self.model.infer_residual(self.residual[0], name)
                np.testing.assert_allclose(result, single.repeat(3, axis=0), atol=1e-5)
                bounded = result[:, 53:] if name == "flame" else result
                self.assertTrue(((bounded >= 0) & (bounded <= bound)).all())

    def test_invalid_inputs(self) -> None:
        for bad in (np.empty((0, 768)), np.zeros(128), np.full(768, np.nan)):
            with self.assertRaises(ValueError):
                self.model.encode_residual(bad)
        with self.assertRaises(ValueError):
            self.model.predict(np.zeros(128), "unknown")
        with self.assertRaises(ValueError):
            self.model.predict(np.zeros(768), "arkit")


class WeightTests(unittest.TestCase):
    def test_incomplete_download_is_discarded(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "retargetingface.weights.urlopen", return_value=io.BytesIO(b"partial")
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    download(Path(folder), ["flame"])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_download_only_one_target_and_reuse(self) -> None:
        def local_copy(url: str, **kwargs):
            return (WEIGHTS / url.rsplit("/", 1)[-1]).open("rb")

        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "retargetingface.weights.urlopen", side_effect=local_copy
            ) as fetch:
                download(Path(folder), ["arkit"])
                download(Path(folder), ["arkit"])
                self.assertEqual(fetch.call_count, 2)
            model = RetargetingFace(folder)
            model.predict(torch.zeros(128), "arkit")
            with self.assertRaises(FileNotFoundError):
                model.predict(torch.zeros(128), "flame")


if __name__ == "__main__":
    unittest.main()
