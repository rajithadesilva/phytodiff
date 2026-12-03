from __future__ import annotations

import unittest

from tomato_recon.train import train_graph, train_joint, train_parametric


class TrainingStageIntegrationTests(unittest.TestCase):
    def test_later_stages_require_stage2(self) -> None:
        for stage in (train_graph, train_parametric, train_joint):
            with self.subTest(stage=stage.__name__):
                with self.assertRaisesRegex(RuntimeError, "requires a Stage 2 implementation"):
                    stage.main([])


if __name__ == "__main__":
    unittest.main()
