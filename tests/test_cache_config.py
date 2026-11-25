from __future__ import annotations

import os
import unittest
from unittest import mock

import diarise
import whisper_transcribe


class SharedModelCacheTests(unittest.TestCase):
    def test_diarise_uses_xdg_model_caches(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"XDG_CACHE_HOME": "/shared/cache"},
            clear=True,
        ):
            diarise.configure_hf_cache()

            self.assertEqual(os.environ["HF_HOME"], "/shared/cache/huggingface")
            self.assertEqual(os.environ["TORCH_HOME"], "/shared/cache/torch")

    def test_standalone_transcriber_preserves_explicit_overrides(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "XDG_CACHE_HOME": "/shared/cache",
                "HF_HOME": "/custom/huggingface",
                "TORCH_HOME": "/custom/torch",
            },
            clear=True,
        ):
            whisper_transcribe.configure_hf_cache()

            self.assertEqual(os.environ["HF_HOME"], "/custom/huggingface")
            self.assertEqual(os.environ["TORCH_HOME"], "/custom/torch")


if __name__ == "__main__":
    unittest.main()
