"""The pilot's four inputs on the real caches: the same points and the same rows (ADR 0006 A2)."""

from pathlib import Path

import numpy as np
import pytest

from hft.config import load_config
from hft.datasets.bench import cache_dirs
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.runner import RunnerError
from hft.train.pilot_worker import variant_spec

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def test_the_variants_share_points_and_rows_on_the_real_val_days():
    cfg = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml")
    try:
        dirs = cache_dirs(cfg)
    except RunnerError as exc:
        pytest.skip(str(exc))
    sets = {
        v: WindowDataset(
            cfg,
            Split.VAL,
            feature_dir=dirs["features"],
            label_dir=dirs["labels"],
            spec=variant_spec(cfg, v),
            labelled=False,
        )
        for v in "ABCD"
    }
    points = sets["C"].eval_points(cfg.pilot.final_val_stride)
    for ds in sets.values():
        for a, b in zip(points, ds.eval_points(cfg.pilot.final_val_stride), strict=True):
            assert np.array_equal(a, b)
    pick = np.sort(np.random.default_rng(0).choice(len(points[1]), 40, replace=False))
    got = {v: ds.read(points[0][pick], points[1][pick]).level for v, ds in sets.items()}
    c = got["C"]
    assert np.array_equal(got["A"], c[:, -100:])
    assert np.array_equal(got["B"], c[:, -91::15])
    assert np.array_equal(got["D"], c[:, -1486::15])
