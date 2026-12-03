from __future__ import annotations

import unittest

from tomato_recon.config import load_config
from tomato_recon.models.pipeline import TomatoReconstructionPipeline


class PipelineIntegrationTests(unittest.TestCase):
    def test_full_pipeline_requires_stage2(self) -> None:
        cfg, _ = load_config("infer")
        with self.assertRaisesRegex(RuntimeError, "requires a Stage 2 implementation"):
            TomatoReconstructionPipeline(cfg)


if __name__ == "__main__":
    unittest.main()
