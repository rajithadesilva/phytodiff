from __future__ import annotations

import pytest

from tomato_recon.infer import main


def test_full_reconstruction_requires_stage2() -> None:
    with pytest.raises(RuntimeError, match="requires a Stage 2 implementation"):
        main([])
