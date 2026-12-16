"""The `label_report` stage: the evidence for the horizon and the threshold (ADR 0003, C4).

It reads the feature cache of **train days only** (`.claude/rules/data-separation.md`), records the
days it read and fails with `LeakError` if it would read a day after the end of train. Everything
it shows comes from the raw mid in the cache (level-0 ticks), never from a representation.

Output: `report.json` (pooled, per regime, per day) and `report.md` in the stage's cache directory.
"""

from datetime import date
from typing import Any

import numpy as np

from hft.config import FeatureReportConfig, FeaturesConfig, LabelEvidenceConfig, SplitsConfig
from hft.datasets.splits import Split, days
from hft.features.report import LeakError
from hft.features.represent import mid_half_ticks
from hft.features.stage import load_day
from hft.labels.evidence import day_evidence, spread_median_bps, summarise
from hft.labels.forward import horizon_steps
from hft.runner import Stage, StageContext
from hft.runner.record import write_json


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def _bps(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def _range(s: dict[str, float] | None, fmt: Any = _pct) -> str:
    return "—" if s is None else f"{fmt(s['min'])} – {fmt(s['max'])}"


def markdown(rep: dict[str, Any]) -> str:
    switch = rep["regime_switch"]
    lines = [
        "# Label evidence (train days only)",
        "",
        f"Days read: {len(rep['days_read'])} train days, {rep['days_read'][0]} … "
        f"{rep['days_read'][-1]}."
        + (f" Publication switch: {switch} (in the total only)." if switch else ""),
        f"Quantiles of |r| from a histogram: {rep['quantile_resolution']}; counts are exact.",
        f"Daily median spread: {_range(rep['daily_median_spread_bps'], _bps)} bps.",
        "",
    ]
    costs = rep["cost_levels_bps"]
    for group, g in rep["groups"].items():
        lines += [f"## Horizons, {group} ({g['days']} days)", ""]
        lines += [
            "| horizon (s) | valid share | exact zeros | q33 \\|r\\| (bps) | median | q90 "
            "| daily median range | " + " | ".join(f"> {c:g} bps" for c in costs) + " |",
            "|---|---|---|---|---|---|---|" + "---|" * len(costs),
        ]
        for h in g["horizons"]:
            q = h["abs_r_bps"]
            lines.append(
                f"| {h['horizon_s']:g} | {_pct(h['valid_share'])} | {_pct(h['zero_share'])} "
                f"| {_bps(q['q33'])} | {_bps(q['q50'])} | {_bps(q['q90'])} "
                f"| {_range(h['daily_median_abs_bps'], _bps)} | "
                + " | ".join(_pct(c["share"]) for c in h["above_cost"])
                + " |"
            )
        lines.append("")
    lines += [
        "## Class balance (DOWN / FLAT / UP)",
        "",
        "Pooled shares in total"
        + (" and in the 100 ms regime (the regime of val and test)" if switch else "")
        + ", and the range of the daily FLAT share across train days.",
        "",
        "| horizon (s) | θ (bps) | all: D / F / U | "
        + ("100 ms: D / F / U | " if switch else "")
        + "daily FLAT, all | daily FLAT q05 – q95 |",
        "|---|---|---|---|---|" + "---|" * bool(switch),
    ]
    total = rep["groups"]["all"]["horizons"]
    recent = rep["groups"]["100ms"]["horizons"] if switch else total
    for h, r in zip(total, recent, strict=True):
        for c, cr in zip(h["classes"], r["classes"], strict=True):
            daily = c["daily"]["flat"]
            q = "—" if daily is None else f"{_pct(daily['q05'])} – {_pct(daily['q95'])}"
            lines.append(
                f"| {h['horizon_s']:g} | {c['threshold_bps']:g} "
                f"| {_pct(c['down'])} / {_pct(c['flat'])} / {_pct(c['up'])} "
                + (
                    f"| {_pct(cr['down'])} / {_pct(cr['flat'])} / {_pct(cr['up'])} "
                    if switch
                    else ""
                )
                + f"| {_range(daily)} | {q} |"
            )
    return "\n".join(lines) + "\n"


def run(ctx: StageContext) -> None:
    f: FeaturesConfig = ctx.config["features"]  # type: ignore[assignment]
    s: SplitsConfig = ctx.config["splits"]  # type: ignore[assignment]
    e: LabelEvidenceConfig = ctx.config["label_evidence"]  # type: ignore[assignment]
    r: FeatureReportConfig = ctx.config["feature_report"]  # type: ignore[assignment]
    cache = ctx.inputs["features"]
    train_end = s.train[1]
    steps = [horizon_steps(h, f.grid_ms) for h in e.horizons_s]

    per_day = {}
    spread: dict[date, float | None] = {}
    for i, d in enumerate(days(s, Split.TRAIN)):
        if d > train_end:
            raise LeakError(f"the label evidence read {d}, after the end of train {train_end}")
        arrays = load_day(cache, d)
        price, block = np.asarray(arrays["price"]), np.asarray(arrays["block"])
        per_day[d] = day_evidence(
            mid_half_ticks(price),
            block,
            steps=steps,
            thresholds_bps=e.thresholds_bps,
            cost_levels_bps=e.cost_levels_bps,
        )
        spread[d] = spread_median_bps(price, block)
        if (i + 1) % 50 == 0:
            ctx.log.info("day %s done (%d)", d, i + 1)

    rep = summarise(
        per_day,
        horizons_s=e.horizons_s,
        thresholds_bps=e.thresholds_bps,
        cost_levels_bps=e.cost_levels_bps,
        switch=r.regime_switch,
        spread_bps=spread,
    )
    rep["days_read"] = [f"{d:%Y-%m-%d}" for d in sorted(per_day)]
    rep["steps"] = steps
    write_json(ctx.output_dir / "report.json", rep)
    (ctx.output_dir / "report.md").write_text(markdown(rep))


LABEL_REPORT = Stage(
    "label_report",
    run,
    config_sections=("features", "splits", "label_evidence", "feature_report"),
    inputs=("features",),
    code=(
        "hft.labels",
        "hft.features.stage",
        "hft.features.represent",
        "hft.features.report",
        "hft.datasets.splits",
    ),
)
