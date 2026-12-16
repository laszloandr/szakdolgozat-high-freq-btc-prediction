"""What every predictor shares: the data it declares and the form of its answer (phase 6).

A predictor is fitted elsewhere (the baselines by their `fit`, DeepLOB by `hft.train`) and answers
with a `Forecast`: a class per decision point and, when it has them, the probabilities behind it.
"""

from dataclasses import asdict, dataclass
from typing import Any, Self

import numpy as np

from hft.datasets.windows import WindowDataset


class SpecMismatch(ValueError):
    """The data a model is asked to read is not the data it was trained on (D16)."""


@dataclass(frozen=True)
class DataSpec:
    """The input a model was built for; saved with it and compared before it predicts."""

    depth: int
    window_steps: int  # rows of a window
    row_step: int  # grid steps between two rows (ADR 0006 A2)
    history_rows: int  # consecutive rows required up to a decision point (ADR 0006 A2)
    price: str  # raw | ticks | bps (ADR 0002 B5)
    volume: str  # raw | log1p (ADR 0002 B6)
    aux: tuple[str, ...]  # in schema order; () is the original DeepLOB

    @classmethod
    def of(cls, ds: WindowDataset) -> Self:
        s = ds.spec
        return cls(
            depth=ds.depth,
            window_steps=s.window,
            row_step=s.row_step,
            history_rows=s.history,
            price=s.price,
            volume=s.volume,
            aux=tuple(s.aux),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(**(data | {"aux": tuple(data["aux"])}))

    def check(self, ds: WindowDataset) -> None:
        mine, other = asdict(self), asdict(DataSpec.of(ds))
        diff = {k: (v, other[k]) for k, v in mine.items() if v != other[k]}
        if diff:
            text = ", ".join(f"{k}: model {a}, data {b}" for k, (a, b) in diff.items())
            raise SpecMismatch(f"the model was built for other data ({text})")


@dataclass(frozen=True)
class Forecast:
    """One answer per decision point, in the order the points were given."""

    pred: np.ndarray  # int8 [n]: DOWN 0, FLAT 1, UP 2
    log_proba: np.ndarray | None = None  # float64 [n, 3]; None: the rule has no probabilities
    logits: np.ndarray | None = None  # float32 [n, 3]: a network's raw output
    ts: np.ndarray | None = None  # int64 [n]: the decision times the batches carried (D14)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
