from __future__ import annotations

import os
import unittest
from unittest import mock

import diarise


class SharedModelCacheTests(unittest.TestCase):
    def test_silero_uses_xdg_torch_cache(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"XDG_CACHE_HOME": "/shared/cache"},
            clear=True,
        ):
            diarise.configure_torch_cache()

            self.assertEqual(os.environ["TORCH_HOME"], "/shared/cache/torch")

    def test_diarise_preserves_explicit_overrides(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "XDG_CACHE_HOME": "/shared/cache",
                "TORCH_HOME": "/custom/torch",
            },
            clear=True,
        ):
            diarise.configure_torch_cache()

            self.assertEqual(os.environ["TORCH_HOME"], "/custom/torch")


if __name__ == "__main__":
    unittest.main()
