"""The horizon pilot's analysis, from stored predictions only (ADR 0007).

`analyse` writes `analysis/<key>/` (`analysis.json`, `report.md`, `evaluation.yaml`) like the window
pilot's. Only seeds with every horizon are used.

The question fixed before the run, per horizon: does DeepLOB order the direction of the moves
within a day better than **every** simple signal, the logistic regression on the six auxiliary
features included? Better means the verdict of `compare.contrast` against each of them, so more
baselines make it harder, not easier. Everything else describes.

The direction AUC is taken within each day and averaged over the days: a model that only leans to
the side a whole day took gains nothing.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hft.config import Config, config_hash, to_plain
from hft.eval import metrics, predictions, relative
from hft.eval.compare import contrast, pooled
from hft.eval.pilot_report import _num, _pct, _table, analysis_key
from hft.labels.forward import FLAT
from hft.models.base import log_softmax
from hft.models.signals import SINGLE
from hft.runner import provenance
from hft.runner.record import write_json

NETWORK = "DeepLOB"
LOGISTIC = "logistic"
BASELINES = (LOGISTIC, *SINGLE)


def _settings(cfg: Config) -> dict[str, Any]:
    c = cfg.evaluation.comparison
    return {
        "block_days": c.block_days,
        "confidence": c.confidence,
        "samples": c.samples,
        "seed": c.seed,
        "seed_noise": c.seed_noise,
    }


def _lean(frame: pl.DataFrame) -> np.ndarray:
    """`log P(UP) / P(DOWN)`."""
    return (frame["logit_up"].cast(pl.Float64) - frame["logit_down"]).to_numpy()


def direction_auc(score: np.ndarray, bps: np.ndarray, day: np.ndarray) -> dict[int, float | None]:
    """Per day, how often a rise scored above a fall. Points without a move are left out."""
    moved = np.isfinite(bps) & (bps != 0)
    return {
        int(d): metrics.auc(score[m], bps[m] > 0)
        for d in np.unique(day)
        for m in [moved & (day == d)]
    }


def _probabilities(frame: pl.DataFrame) -> tuple[dict[str, float], dict[int, float]]:
    """Log-loss and the AUC of moving at all, and the daily log-loss."""
    f = frame.filter(pl.col("y") >= 0)
    y, lp = f["y"].to_numpy().astype(np.int64), log_softmax(predictions.logits(f))
    loss = metrics.log_loss(y, lp)
    return {
        "log_loss": float(loss.mean()),
        "auc_move": metrics.auc(1 - np.exp(lp[:, FLAT]), y != FLAT),
    }, metrics.per_day(loss, f["day"].to_numpy())


def analyse_horizon(
    cfg: Config,
    networks: dict[int, pl.DataFrame],
    signals: pl.DataFrame,
    counts: np.ndarray,
    spacing_s: float,
) -> dict[str, Any]:
    """One horizon. `networks`: predictions by seed; `signals`: the baselines at the same points,
    with the logistic regression's logits; `counts`: the train class counts."""
    ph, ev, kw = cfg.pilot_horizon, cfg.evaluation, _settings(cfg)
    for s, f in networks.items():
        if not all(f[c].equals(signals[c]) for c in ("ts", "y", "change")):
            raise ValueError(f"seed {s} and the signals were not scored on the same points")
    ts, bps = signals["ts"].to_numpy(), predictions.move_bps(signals)
    days, day = np.unique(signals["day"].to_numpy(), return_inverse=True)
    scores = {NETWORK: [_lean(f) for f in networks.values()], LOGISTIC: [_lean(signals)]}
    scores |= {c: [signals[f"score_{c}"].to_numpy()] for c in SINGLE}

    auc = {n: [direction_auc(x, bps, day) for x in xs] for n, xs in scores.items()}
    use = [d for d in range(len(days)) if all(a[d] is not None for xs in auc.values() for a in xs)]
    daily = {
        n: {s: {d: xs[i % len(xs)][d] for d in use} for i, s in enumerate(networks)}
        for n, xs in auc.items()
    }
    against = (
        {b: contrast(daily[NETWORK], daily[b], lower_is_better=False, **kw) for b in BASELINES}
        if use
        else {}
    )

    y = signals.filter(pl.col("y") >= 0)["y"].to_numpy().astype(np.int64)
    prior = np.asarray(counts, np.float64) / np.sum(counts)
    proba, loss = {}, {}
    for name, frames in ((NETWORK, list(networks.values())), (LOGISTIC, [signals])):
        got = [_probabilities(f) for f in frames]
        proba[name] = {k: float(np.mean([g[0][k] for g in got])) for k in got[0][0]}
        loss[name] = {s: got[i % len(got)][1] for i, s in enumerate(networks)}

    rel, out = ph.relative, {}
    judged = np.arange(2 * rel.history_days, len(days))  # the days that have a cut-off
    reach = np.isin(day, judged)
    drift = float(np.nanmean(bps[reach])) if reach.any() else None
    for name, xs in scores.items():
        # a simple signal has no seeds; a network with one has no verdict
        judge = kw if name == NETWORK else kw | {"seed_noise": False}
        zs = [relative.standardise(x, ts, rel.history_days) for x in xs]
        tops = []
        for z in zs:
            at = np.flatnonzero(relative.strongest(z, ts, rel.history_days, ph.top_share))
            tops.append(relative.Events(at, np.sign(z[at]).astype(np.int64)))
        out[name] = {
            "direction_auc": float(np.mean([daily[name][s][d] for s in networks for d in use]))
            if use
            else None,
            "top": _top(tops, bps, day, reach, drift, judge),
            "clusters": {
                str(scale): relative.cluster_report(
                    zs,
                    ts,
                    bps,
                    ev.clusters,
                    rel,
                    scale_s=scale,
                    spacing_s=spacing_s,
                    permutations=ev.comparison.permutations,
                    **judge,
                )
                for scale in ev.clusters.scales_s
            },
        } | proba.get(name, {})
    return {
        "points": len(y),
        "days": len(days),
        "auc_days": len(use),
        "shares": dict(
            zip(metrics.CLASSES, (np.bincount(y, minlength=3) / len(y)).tolist(), strict=True)
        ),
        "drift_bps": drift,
        "mean_absolute_bps": float(np.nanmean(np.abs(bps))),
        "prior_log_loss": float(-np.log(prior[y]).mean()),
        "scorers": out,
        "against": against,
        "log_loss_against_logistic": contrast(
            loss[NETWORK], loss[LOGISTIC], lower_is_better=True, **kw
        ),
        "beats_every_baseline": bool(against)
        and all(c["verdict"] == "first better" for c in against.values()),
        "clears_the_fee": _above(out[NETWORK]["top"]["gross"], ev.cost_bps),
    }


def _above(p: dict[str, Any], level: float) -> bool:
    """Every seed and both intervals lie above `level`."""
    return (
        p["interval"] is not None
        and p["seed_interval"] is not None
        and min(*p["by_seed"], p["interval"][0], p["seed_interval"][0]) > level
    )


def _top(
    tops: list[relative.Events],
    bps: np.ndarray,
    day: np.ndarray,
    reach: np.ndarray,
    drift: float | None,
    kw: dict[str, Any],
) -> dict[str, Any]:
    """The strongest points of one scorer: how many, on which side, and what they earned. A skewed
    score takes them all on one side; `excess` is then what it earned beyond holding that side."""
    n = int(day.max()) + 1
    points = np.bincount(day[reach], minlength=n)
    live = points > 0
    daily = np.array([np.bincount(day[e.at], minlength=n)[live] / points[live] for e in tops])

    def of(values: np.ndarray, what: str) -> dict[str, Any]:
        rows = [relative.parts(e, values, day, n, what) for e in tops]
        return pooled(relative.stack(rows), **kw)

    sides = np.concatenate([e.side for e in tops])
    return {
        "share": float(np.mean([len(e.at) for e in tops]) / points.sum()) if live.any() else 0.0,
        "share_by_day": [float(daily.min()), float(daily.max())] if live.any() else None,
        "up_share": float((sides > 0).mean()) if len(sides) else None,
        "gross": of(bps, "gross"),
        "excess": of(bps - (drift or 0.0), "gross"),
        "hit": of(bps, "hit"),
    }


def supported(yes: list[bool]) -> list[bool]:
    """A yes next to another yes. Six horizons ask the question six times, so a lone yes may be
    chance; neighbouring horizons share their signal (ADR 0007 A4)."""
    return [
        y and any(yes[j] for j in (i - 1, i + 1) if 0 <= j < len(yes)) for i, y in enumerate(yes)
    ]


def horizon_key(cfg: Config) -> str:
    text = analysis_key(cfg.evaluation) + config_hash(to_plain(cfg.pilot_horizon))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def analyse(run_dir: Path, cfg: Config) -> Path:
    """Write the analysis of a horizon pilot; returns its directory. What was trained comes from
    the run, how it is judged from `cfg`."""
    ran = Config.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text()))
    p, horizons = ran.pilot, ran.pilot_horizon.horizons
    spacing_s = p.final_val_stride * ran.features.grid_ms / 1000

    def where(seed: int, name: str) -> Path:
        return run_dir / "settings" / f"{seed}-{name}"

    seeds = [
        s for s in p.seeds if all((where(s, h.name) / "result.json").is_file() for h in horizons)
    ]
    if not seeds:
        raise ValueError(f"{run_dir.name} has no seed with every horizon")
    results = {}
    for h in horizons:
        base = run_dir / "signals" / h.name
        fitted = json.loads((base / "result.json").read_text())
        networks = {s: pl.read_parquet(where(s, h.name) / "predictions.parquet") for s in seeds}
        results[h.name] = {
            "horizon_s": h.horizon_s,
            "threshold_bps": h.threshold_bps,
            "logistic": fitted["logistic"],
            "val_log_loss_by_epoch": np.mean(
                [
                    [e["val_log_loss"] for e in json.loads(f.read_text())["epochs"]]
                    for s in seeds
                    for f in [where(s, h.name) / "result.json"]
                ],
                axis=0,
            ).tolist(),
        } | analyse_horizon(
            cfg,
            networks,
            pl.read_parquet(base / "signals.parquet"),
            np.array(fitted["train_class_counts"]),
            spacing_s,
        )
    yes = [r["beats_every_baseline"] for r in results.values()]
    for r, s in zip(results.values(), supported(yes), strict=True):
        r["supported_by_a_neighbour"] = s
    sha, dirty = provenance.git_state(provenance.PROJECT_ROOT)
    analysis = {
        "run_id": run_dir.name,
        "key": horizon_key(cfg),
        "analysed_with": {"git_sha": sha, "dirty": dirty},
        "evaluation": to_plain(cfg.evaluation),
        "pilot_horizon": to_plain(cfg.pilot_horizon),
        "seeds": seeds,
        "horizons": results,
    }
    out = run_dir / "analysis" / analysis["key"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "analysis.json", analysis)
    chosen = {k: analysis[k] for k in ("evaluation", "pilot_horizon")}
    (out / "evaluation.yaml").write_text(yaml.safe_dump(chosen, sort_keys=False))
    (out / "report.md").write_text(markdown(analysis))
    return out


# --- the report -----------------------------------------------------------------------------------


def _span(i: list[float] | tuple[float, float] | None, k: float = 1, digits: int = 2) -> str:
    return "–" if i is None else f"{k * i[0]:.{digits}f} … {k * i[1]:.{digits}f}"


def _of(p: dict[str, Any], k: float = 1, digits: int = 2) -> str:
    """Value and interval over days; a star where the verdict holds, seeds included."""
    if p["value"] is None:
        return "–"
    star = "" if p["verdict"] == "inconclusive" else " \\*"
    return f"{k * p['value']:.{digits}f} ({_span(p['interval'], k, digits)}){star}"


def _answer(h: dict[str, Any]) -> str:
    if not h["beats_every_baseline"]:
        return "not shown"
    return "**yes**" if h["supported_by_a_neighbour"] else "alone: may be chance"


def _time(s: float) -> str:
    return f"{s / 60:g} min" if s >= 60 else f"{s:g} s"


def markdown(a: dict[str, Any]) -> str:
    fee, share = a["evaluation"]["cost_bps"], a["pilot_horizon"]["top_share"]
    hs = a["horizons"]
    names = (NETWORK, *BASELINES)
    first = next(iter(hs.values()))
    out = [
        f"# Horizon pilot, run `{a['run_id']}`",
        "",
        f"Val only, {first['days']} days, seeds {a['seeds']}. DeepLOB's numbers are means over its "
        "seeds. Not a result under evaluation-protocol.md: short training, sampled val points.",
        "",
        "## The question: does DeepLOB order the direction better than every simple signal?",
        "",
        "Direction AUC within a day, averaged over the days; 0.5 is a coin. Below it, DeepLOB "
        "minus the baseline (95 % over days), and the verdict, which also needs every seed on one "
        "side and the t-interval over the seeds. *Inconclusive* is not equality.",
        "",
        "The question is asked once per horizon, so a yes counts only next to another one. *Not "
        "shown* does not mean that the network is no better: with three seeds a true gain of 0.01 "
        "is found less than half of the time.",
        "",
    ]
    rows = [
        [_time(h["horizon_s"])]
        + [_num(h["scorers"][n]["direction_auc"], 4) for n in names]
        + [_answer(h)]
        for h in hs.values()
    ]
    out += _table(["Horizon", *names, "Beats every one"], rows)
    rows = [
        [_time(h["horizon_s"])]
        + [
            f"{c['difference']:+.4f} ({_span(c['interval'], digits=4)}), {c['verdict']}"
            for c in h["against"].values()
        ]
        for h in hs.values()
        if h["against"]
    ]
    out += _table(["Horizon", *(f"− {b}" for b in BASELINES)], rows)

    out += [
        "## What the strongest signals earn before costs",
        "",
        f"Gross bps, mid to mid, where the score's distance from its median exceeds the "
        f"{1 - share:.0%} quantile of its own previous days. In brackets 95 % over days, which "
        "leaves the seeds' spread out; a star marks a difference from 0 that holds over the seeds "
        f"too. The round-trip fee is {fee:g} bps. Not a backtest. *Drift* is what always buying "
        "gave on the same days.",
        "",
    ]
    rows = [
        [_time(h["horizon_s"]), _num(h["drift_bps"], 2), _num(h["mean_absolute_bps"], 1)]
        + [_of(h["scorers"][n]["top"]["gross"]) for n in names]
        + ["**yes**" if h["clears_the_fee"] else "not shown"]
        for h in hs.values()
    ]
    out += _table(["Horizon", "Drift", "Mean move", *names, "DeepLOB clears the fee"], rows)
    out += [
        "Beyond the drift of the side taken, gross bps. A skewed score takes nearly all its points "
        "on one side, so read this with the share of UP below:",
        "",
    ]
    rows = [
        [_time(h["horizon_s"]), *(_of(h["scorers"][n]["top"]["excess"]) for n in names)]
        for h in hs.values()
    ]
    out += _table(["Horizon", *names], rows)
    out += ["Right side among the moves, %:", ""]
    rows = [
        [_time(h["horizon_s"])] + [_num(None if v is None else 100 * v, 1) for v in values]
        for h in hs.values()
        for values in [[h["scorers"][n]["top"]["hit"]["value"] for n in names]]
    ]
    out += _table(["Horizon", *names], rows)
    out += ["Share of points taken (lowest and highest day); of them, UP:", ""]
    rows = [
        [_time(h["horizon_s"])]
        + [
            f"{_pct(x['share'])} ({_span(x['share_by_day'], 100, 1)}); {_pct(x['up_share'])}"
            for n in names
            for x in [h["scorers"][n]["top"]]
        ]
        for h in hs.values()
    ]
    out += _table(["Horizon", *names], rows)

    out += ["## Probabilities", ""]
    rows = []
    for h in hs.values():
        n, g, c = h["scorers"][NETWORK], h["scorers"][LOGISTIC], h["log_loss_against_logistic"]
        rows.append(
            [_time(h["horizon_s"]), f"{h['threshold_bps']:g}"]
            + [" / ".join(_pct(x) for x in h["shares"].values())]
            + [_num(h["prior_log_loss"], 4), _num(g["log_loss"], 4), _num(n["log_loss"], 4)]
            + [f"{c['difference']:+.4f} ({_span(c['interval'], digits=4)}), {c['verdict']}"]
            + [_num(g["auc_move"]), _num(n["auc_move"])]
            + [" ".join(f"{x:.4f}" for x in h["val_log_loss_by_epoch"])]
        )
    head = ["Horizon", "Threshold, bps", "DOWN / FLAT / UP", "Log-loss: prior", LOGISTIC, NETWORK]
    head += ["DeepLOB − logistic", "AUC move: logistic", NETWORK, "DeepLOB by epoch"]
    out += _table(head, rows)

    r = a["pilot_horizon"]["relative"]
    out += [
        "## Directional clusters on a relative scale",
        "",
        f"Every score is measured against its previous {r['history_days']} days (median, median "
        f"absolute deviation); a vote is a deviation of {r['vote_min']:g}. Agreement, duration and "
        "time open describe the predictions; the hit rate and the gross bps what followed, once "
        "per cluster. *Outside*: votes while no cluster is open, those that build one up included. "
        "*Matched*: votes inside a cluster minus those outside of the same day and strength, what "
        "persistence adds. Brackets and stars as above. *p*: "
        "against the same clusters paired with another day's returns. *Weighted excess*: the "
        "agreement-weighted gross bps above that null. Among this many rows some differences "
        "arise by chance.",
        "",
    ]
    head = ["Scale", "", "Votes", "A day", "Minutes, median", "Open", "Agreement", "Hit %: cluster"]
    head += ["outside", "difference", "p", "Gross: cluster", "outside", "difference", "p"]
    head += ["Matched, hit %", "Matched, gross", "Weighted excess"]
    for h in hs.values():
        out += [f"### {_time(h['horizon_s'])} ahead", ""]
        rows = []
        for scale in a["evaluation"]["clusters"]["scales_s"]:
            for n in names:
                c = h["scorers"][n]["clusters"][str(scale)]
                row = [_time(scale), n, _pct(c["vote_share"]), _num(c["clusters_per_day"], 1)]
                row += [_num(c["duration_s"]["median"] / 60 if c["duration_s"] else None, 1)]
                row += [_pct(c["time_open"]), _num(c["agreement_at_opening"], 2)]
                for what, k, digits in (("hit", 100, 1), ("gross", 1, 2)):
                    x, null = c[what], c["null"][what]
                    v = x["outside"]["value"]
                    row += [
                        _num(
                            None if x["cluster"]["value"] is None else k * x["cluster"]["value"],
                            digits,
                        ),
                        _num(None if v is None else k * v, digits),
                        _of(x["cluster_minus_outside"], k, digits),
                        _num(null["p_value"] if null else None),
                    ]
                row += [_of(c["hit"]["matched"], 100, 1), _of(c["gross"]["matched"])]
                rows.append([*row, _num(c["agreement_weighted_excess"], 2)])
        out += _table(head, rows)
    return "\n".join(out)
