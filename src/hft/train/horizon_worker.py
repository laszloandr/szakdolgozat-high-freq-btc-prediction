"""The simple signals of one horizon, in a process of their own (ADR 0007).

Run as `python -m hft.train.horizon_worker <request.json> <result.json>`. Fits the logistic
regression on the train samples the network sees with the first seed, all epochs together, and
writes `signals.parquet`: the val points of the pilot's last epoch with the regression's logits and
the four single signals. Reads train, warm-up (statistics) and val; never the test split.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hft.config import Config, DatasetConfig
from hft.datasets.splits import Split
from hft.datasets.windows import Points, WindowDataset
from hft.eval import predictions
from hft.features.represent import MODEL_AUX
from hft.models.signals import Logistic, single_signals, trailing_means
from hft.train.pilot_worker import _seeded, variant_spec


def sampled_points(ds: WindowDataset, epochs: int) -> Points:
    """The decision points of the first `epochs` training epochs, in time order."""
    each = [ds.train_points(e, shuffle=False) for e in range(epochs)]
    d, r = (np.concatenate([x[i] for x in each]) for i in (0, 1))
    order = np.lexsort((r, d))
    return d[order], r[order]


def signals(cfg: Config, req: dict[str, Any], out: Path) -> dict[str, Any]:
    ph, p, started = cfg.pilot_horizon, cfg.pilot, time.perf_counter()
    cfg = _seeded(cfg, p.seeds[0])
    spec = DatasetConfig.model_validate(
        variant_spec(cfg, ph.variant).model_dump() | {"aux": MODEL_AUX}
    )
    features, labels = Path(req["feature_dir"]), Path(req["label_dir"])
    train = WindowDataset(cfg, Split.TRAIN, feature_dir=features, label_dir=labels, spec=spec)
    val = WindowDataset(
        cfg, Split.VAL, feature_dir=features, label_dir=labels, spec=spec, labelled=False
    )
    grid_ms = cfg.features.grid_ms
    rows = [round(s * 1000) // grid_ms for s in ph.logistic_s]

    points = sampled_points(train, p.epochs)
    x = trailing_means(train, points, rows).reshape(len(points[1]), -1)
    y = train.outcome(*points).y
    model = Logistic.fit(x, y)
    fitted_s = time.perf_counter() - started

    points = val.eval_points(p.final_val_stride)
    short = trailing_means(val, points, [1, round(ph.flow_s * 1000) // grid_ms])
    frame = predictions.points_frame(val, points)
    forecast = model.predict(
        trailing_means(val, points, rows).reshape(len(points[1]), -1), frame["ts"].to_numpy()
    )
    frame = predictions.with_forecast(frame, forecast).with_columns(
        *(
            pl.Series(f"score_{name}", v)
            for name, v in single_signals(short[:, 0], short[:, 1], spec.aux).items()
        )
    )
    predictions.write(frame, out / "signals.parquet")
    return {
        "train_class_counts": train.class_counts().tolist(),
        "logistic": {
            "samples": len(y),
            "iterations": model.iterations,
            "features": [f"{c} {s:g} s" for s in ph.logistic_s for c in spec.aux],
            "mean": model.mean.tolist(),
            "scale": model.scale.tolist(),
            "weights": model.weights.tolist(),
        },
        "points": len(frame),
        "fit_s": fitted_s,
        "elapsed_s": time.perf_counter() - started,
    }


def main(argv: list[str]) -> int:
    request, result = Path(argv[0]), Path(argv[1])
    req = json.loads(request.read_text())
    out = signals(Config.model_validate(req["config"]), req, result.parent)
    out["code"] = str(Path(__file__).parents[1])
    result.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
