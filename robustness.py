"""Paired perturbations applied after the fixed case has been loaded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from methods import (
    validate_loss_order,
)


def perturb_plts_tensor(base: np.ndarray, rng: np.random.Generator, log_sd: float = 0.12) -> np.ndarray:
    changed = np.zeros_like(base)
    for index in np.ndindex(base.shape[:-1]):
        p = base[index]
        mask = p > 0
        q = p.copy()
        q[mask] *= np.exp(rng.normal(0.0, log_sd, mask.sum()))
        q /= q.sum()
        changed[index] = q
    return changed


def perturb_operations(
    vessels: pd.DataFrame, inspectors: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    changed_v = vessels.copy()
    for i, row in changed_v.iterrows():
        for action in ("P", "B"):
            factor = rng.uniform(0.90, 1.10)
            changed_v.loc[i, f"duration_{action}"] = max(
                1, int(round(row[f"duration_{action}"] * factor))
            )
        earliest = int(np.clip(row["earliest_slot"] + rng.integers(-1, 2), 0, 23))
        latest = int(np.clip(row["latest_slot"] + rng.integers(-1, 2), 1, 24))
        required = int(
            changed_v.loc[i, "duration_P"] if row["mandatory"] else changed_v.loc[i, "duration_B"]
        )
        if latest - earliest < required:
            latest = min(24, earliest + required)
            earliest = max(0, latest - required)
        changed_v.loc[i, "earliest_slot"] = earliest
        changed_v.loc[i, "latest_slot"] = latest

    changed_i = inspectors.copy()
    for i, row in changed_i.iterrows():
        start = int(np.clip(row["availability_start"] + rng.integers(-1, 2), 0, 22))
        end = int(np.clip(row["availability_end"] + rng.integers(-1, 2), start + 2, 24))
        changed_i.loc[i, "availability_start"] = start
        changed_i.loc[i, "availability_end"] = end
    return changed_v, changed_i


def perturb_losses(losses: Mapping[str, float], rng: np.random.Generator) -> dict[str, float]:
    for _ in range(100):
        changed = dict(losses)
        for key in ("PN", "BP", "BN", "NP"):
            changed[key] *= rng.uniform(0.85, 1.15)
        try:
            validate_loss_order(changed)
            return changed
        except ValueError:
            continue
    raise RuntimeError("Could not draw an order-preserving loss perturbation.")


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, adjusted_sorted)
    return adjusted


def draws(case, base, n):
    """Draw only perturbations. The reference case is always read from the input tables."""
    rng = np.random.default_rng(20260903)
    for replication in range(1, n + 1):
        x = perturb_plts_tensor(case["assessments"], rng)
        losses = perturb_losses(base["losses"], rng)
        v, i = perturb_operations(case["vessels"], case["inspectors"], rng)
        yield replication, x, losses, v, i


def run(case, base, n):
    from case import RESULTS_DIR
    from experiments import matched
    from methods import (
        aggregate_criteria_weights,
        aggregate_experts,
        expert_consensus,
        greedy_schedule,
        pl_vikor,
        schedule_milp,
        three_way_decisions,
        verify_schedule,
    )

    rows = []
    schedules = []
    original = base["schedule_result"].schedule.action.to_numpy()
    for rep, x, losses, v, i in draws(case, base, n):
        if rep == 1 or rep % 25 == 0:
            print("Replication", rep, "of", n, flush=True)
        w = expert_consensus(x)[1]
        idx = pl_vikor(aggregate_experts(x, w), aggregate_criteria_weights(base["individual_bwm"], w))
        for mode in ["assessment", "loss", "operations", "joint"]:
            vv, ii = (v, i) if mode in ("operations", "joint") else (case["vessels"], case["inspectors"])
            ind = idx if mode in ("assessment", "joint") else base["vikor"]
            s, q = ind["S"], ind["Q"]
            tw = three_way_decisions(s, losses if mode in ("loss", "joint") else base["losses"])
            plan = schedule_milp(
                vv, ii, tw["regrets"], q, supports=s, decision_risks=tw["risks"], time_limit=8
            )
            if not plan.success:
                stage = plan.solver["stages"][-1]
                if len(plan.solver["stages"]) != 1 or stage["status_code"] != 2:
                    raise RuntimeError((rep, mode, stage))
                rows.append(dict(replication=rep, mode=mode, feasible=False))
                continue
            repair = greedy_schedule(
                vv, ii, tw["nominal_action"], tw["regrets"], q, supports=s, decision_risks=tw["risks"]
            )
            plans = {"Integrated": plan, "Classification repair": repair}
            if mode == "joint":
                plans.update(matched(vv, ii, tw, q, s, limit=8, weighted=False))
                schedules.append(plan.schedule.assign(replication=rep))
            for name, method in plans.items():
                if not method.success or not all(verify_schedule(vv, ii, method.schedule).values()):
                    raise RuntimeError((rep, mode, name, method.solver))
                m = method.metrics
                rows.append(
                    dict(
                        replication=rep,
                        mode=mode,
                        method=name,
                        feasible=True,
                        TAR=m["total_regret"],
                        MRE=m["missed_risk_exposure"],
                        OT=m["total_overtime_slots"],
                        NRWC=m["normalized_risk_weighted_completion"],
                        retention=np.mean(method.schedule.action.to_numpy() == original),
                    )
                )
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS_DIR / "perturbation_runs.csv", index=False)
    valid = raw[raw.feasible]
    metrics = ["TAR", "OT", "NRWC", "MRE", "retention"]
    stats = []
    for (mode, name), frame in valid.groupby(["mode", "method"]):
        for metric in metrics:
            y = frame[metric]
            margin = 1.96 * y.sem()
            stats.append(
                dict(
                    mode=mode,
                    method=name,
                    metric=metric,
                    n=len(y),
                    mean=y.mean(),
                    lower=y.mean() - margin,
                    upper=y.mean() + margin,
                )
            )
    pd.DataFrame(stats).to_csv(RESULTS_DIR / "perturbation_summary.csv", index=False)
    from scipy.stats import wilcoxon

    comparisons = []
    for mode, frame in valid.groupby("mode"):
        for col in ["TAR", "OT", "NRWC"]:
            pairs = frame.pivot(index="replication", columns="method", values=col)
            diff = pairs["Integrated"] - pairs["Classification repair"]
            p = 1.0 if np.allclose(diff, 0) else wilcoxon(diff, zero_method="pratt").pvalue
            margin = 1.96 * diff.sem()
            comparisons.append(
                dict(
                    mode=mode,
                    metric=col,
                    n=len(diff),
                    difference=diff.mean(),
                    lower=diff.mean() - margin,
                    upper=diff.mean() + margin,
                    sign_effect=np.sign(diff).mean(),
                    p=p,
                )
            )
    tests = pd.DataFrame(comparisons)
    tests["holm"] = holm_adjust(tests.p)
    tests.to_csv(RESULTS_DIR / "paired_tests.csv", index=False)
    h = pd.concat(schedules, ignore_index=True)
    pd.crosstab(h.vessel_id, h.action, normalize="index").to_csv(RESULTS_DIR / "action_frequencies.csv")
