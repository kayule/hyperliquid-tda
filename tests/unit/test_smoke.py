"""Smoke tests: the package imports and its defaults are the documented ones."""

from __future__ import annotations

import tda_reversals


def test_package_version() -> None:
    assert tda_reversals.__version__ == "1.0.0"


def test_tda_constructions_import() -> None:
    from tda_reversals.tda.constructions import PDBookConstruction, PDFlowConstruction

    book = PDBookConstruction(depth_levels=20)
    flow = PDFlowConstruction(n_trades=200)

    assert book.depth_levels == 20
    assert flow.n_trades == 200


def test_walk_forward_default_config() -> None:
    from tda_reversals.models.walk_forward import WalkForwardSplitter

    splitter = WalkForwardSplitter()
    assert splitter.train_days == 35
    assert splitter.val_days == 7
    assert splitter.test_days == 7
    assert splitter.step_days == 7
