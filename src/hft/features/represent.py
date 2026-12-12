"""Representations computed from the grid cache when samples are read (decision 23; ADR 0002 B5–B7).

One set of pure functions, used both by the statistics (`hft.features.normalize`) and, from phase 5,
by the dataset, so that the two can never disagree. Nothing here looks at another grid point except
`mid_return`, which uses the previous point of the same block.

- Level block, decision-8 layout `[ask_p, ask_s, bid_p, bid_s]` per level:
  - price `raw` (the price), `ticks` (`(price - mid) / tick`), `bps` (`(price / mid - 1) * 1e4`);
  - volume `raw` (base-asset size) or `log1p` (`log(1 + size)`).
- Auxiliary columns, in schema order `AUX_COLUMNS`; OBI always from raw sizes. Only `MODEL_AUX`
  may be a model input; `DIAGNOSTIC_AUX` serve the feature report.
"""

from collections.abc import Mapping

import numpy as np

PRICE_REPRS = ("raw", "ticks", "bps")
VOLUME_REPRS = ("raw", "log1p")
DERIVED_AUX = ("mid_return", "obi_l1", "obi_l10")
STORED_AUX = ("net_ofi", "absolute_ofi_sum", "net_ofi_deep", "update_count", "book_age_ms")
AUX_COLUMNS = DERIVED_AUX + STORED_AUX
# Diagnostics only, never model inputs: they encode Bybit's publication regime (ADR 0002 A16).
DIAGNOSTIC_AUX = ("update_count", "book_age_ms")
MODEL_AUX = tuple(c for c in AUX_COLUMNS if c not in DIAGNOSTIC_AUX)


def mid_half_ticks(price: np.ndarray) -> np.ndarray:
    """`ask_0 + bid_0` in ticks: twice the mid, exact (int64)."""
    return price[:, 0].astype(np.int64) + price[:, 1].astype(np.int64)


def prices(price: np.ndarray, scale: int, representation: str) -> np.ndarray:
    """Price columns (cache order: ask_0, bid_0, ask_1, …) in the given representation, float64."""
    if representation == "raw":
        return price / scale  # correctly rounded: equals the stored decimal exactly
    mid2 = mid_half_ticks(price)[:, None]
    twice_distance = 2 * price.astype(np.int64) - mid2  # in half ticks, exact
    if representation == "ticks":
        return twice_distance / 2
    if representation == "bps":
        return twice_distance / mid2 * 1e4
    raise ValueError(f"unknown price representation {representation!r}; one of {PRICE_REPRS}")


def volumes(size: np.ndarray, representation: str) -> np.ndarray:
    """Size columns in the given representation, float64."""
    s = size.astype(np.float64)
    if representation == "raw":
        return s
    if representation == "log1p":
        return np.log1p(s)
    raise ValueError(f"unknown volume representation {representation!r}; one of {VOLUME_REPRS}")


def level_block(
    price: np.ndarray, size: np.ndarray, scale: int, price_repr: str, volume_repr: str
) -> np.ndarray:
    """`[n, 4 * depth]` float64 in the layout `[ask_p, ask_s, bid_p, bid_s]` per level."""
    p = prices(price, scale, price_repr)
    v = volumes(size, volume_repr)
    n, cols = p.shape
    out = np.empty((n, 2 * cols))
    out[:, 0::4] = p[:, 0::2]  # ask price
    out[:, 1::4] = v[:, 0::2]  # ask size
    out[:, 2::4] = p[:, 1::2]  # bid price
    out[:, 3::4] = v[:, 1::2]  # bid size
    return out


def aux_column(cache: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """One auxiliary column as float64, from the grid cache arrays."""
    if name in STORED_AUX:
        return cache[name].astype(np.float64)
    if name == "mid_return":
        # By the edge rule a usable point's previous point lies in the same block (it may itself
        # be the block's first point, stored as -1), so the return is defined exactly there.
        mid2 = mid_half_ticks(cache["price"]).astype(np.float64)
        usable = cache["block"] >= 0
        out = np.full(len(mid2), np.nan)
        out[1:] = np.where(usable[1:], mid2[1:] / mid2[:-1] - 1, np.nan)
        return out
    if name in ("obi_l1", "obi_l10"):
        size = cache["size"].astype(np.float64)
        if name == "obi_l1":
            ask, bid = size[:, 0], size[:, 1]
        else:
            ask, bid = size[:, 0::2].sum(axis=1), size[:, 1::2].sum(axis=1)
        return (bid - ask) / (bid + ask)
    raise ValueError(f"unknown auxiliary column {name!r}; one of {AUX_COLUMNS}")
