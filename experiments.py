"""Comparisons, ablations and one-factor sensitivity analyses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from case import CRITERIA, DATA, compute_core, descending_ranks
from methods import (
    ACTION_INDEX,
    ACTIONS,
    cairang_js_rt_moora_twd,
    chen_yin_three_way_todim,
    gao_interval_topsis_twd,
    greedy_schedule,
    pl_topsis,
    pl_vikor,
    plts_dispersion,
    plts_score,
    schedule_milp,
    three_way_decisions,
    wang_pl_pt_twd,
    verify_schedule,
)
from scipy.stats import kendalltau, spearmanr


def vikor_from_risk(risk: np.ndarray, weights: Sequence[float], v: float = 0.5) -> dict[str, np.ndarray]:
    """Compute S, R, and normalized Q from a supplied criterion-risk matrix."""

    x = np.asarray(risk, dtype=float)
    w = np.asarray(weights, dtype=float)
    support = x @ w
    weighted = x * w[None, :]
    regret = weighted.max(axis=1) / w.max()
    s_range = support.max() - support.min()
    r_range = regret.max() - regret.min()
    sn = np.zeros_like(support) if np.isclose(s_range, 0.0) else (support - support.min()) / s_range
    rn = np.zeros_like(regret) if np.isclose(r_range, 0.0) else (regret - regret.min()) / r_range
    return {
        "criterion_risk": x,
        "S": support,
        "R": regret,
        "Q": v * sn + (1.0 - v) * rn,
        "critical_criterion": weighted.argmax(axis=1),
    }


def planning_metric_row(
    method: str,
    result,
    threeway: Mapping[str, np.ndarray],
    qvals: Sequence[float],
    vessels: pd.DataFrame,
) -> dict[str, object]:
    if not result.success:
        return {"method": method, "feasible": False}
    action_idx = result.schedule["action"].map(ACTION_INDEX).to_numpy()
    risks = np.asarray(threeway["risks"])
    completion = result.schedule["completion_slot"].fillna(0.0).to_numpy(float)
    start = result.schedule["start_slot"].fillna(0.0).to_numpy(float)
    earliest = vessels["earliest_slot"].to_numpy(float)
    row = {"method": method, "feasible": True, **result.metrics}
    row.update(
        {
            "realized_decision_loss": float(risks[np.arange(len(vessels)), action_idx].sum()),
            "unnecessary_priority_inspections": int(
                np.sum((action_idx == ACTION_INDEX["P"]) & (threeway["nominal_action"] != "P"))
            ),
            "missed_nominal_priority": int(
                np.sum((action_idx != ACTION_INDEX["P"]) & (threeway["nominal_action"] == "P"))
            ),
            "maximum_start_delay_slots": float(
                np.max(np.where(action_idx != ACTION_INDEX["N"], start - earliest, 0.0))
            ),
            "mean_priority_completion_slot": float(
                np.mean(completion[action_idx == ACTION_INDEX["P"]])
                if np.any(action_idx == ACTION_INDEX["P"])
                else np.nan
            ),
            "solver_runtime_seconds": float(result.solver.get("total_runtime_seconds", 0.0)),
            "solver": result.solver.get("solver", ""),
        }
    )
    return row


def run_comparisons(
    case: Mapping[str, object], baseline: Mapping[str, object]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run five recent/common assessment comparators and three planning baselines.

    The external assessment methods receive the same constructed judgments and
    the same baseline criterion weights where their source formulations accept
    exogenous weights.  Their scores are then propagated through one common
    loss matrix and one common scheduler.  This separates assessment-induced
    differences from operational-model differences.
    """

    group = baseline["group_plts"]
    w = baseline["criterion_weights"]
    full = baseline["vikor"]
    scores = np.apply_along_axis(plts_score, -1, group)
    topsis_score = pl_topsis(group, w)
    topsis = {
        "S": topsis_score,
        "R": topsis_score,
        "Q": topsis_score,
        "native_action": np.full(len(topsis_score), "ranking only", dtype=object),
    }

    # Wang and Cairang require a prespecified binary state set.  The benchmark
    # uses a declared 0.55 cutoff on the unweighted mean expert-assessment score
    # instead of defining states from any comparator's output.
    reference_state_score = scores.mean(axis=1)
    state_mask = reference_state_score >= 0.55
    chen = chen_yin_three_way_todim(group, w, theta=1.0)
    wang = wang_pl_pt_twd(group, w, state_mask)
    gao = gao_interval_topsis_twd(case["assessments"], w, sigma=0.25)
    cairang = cairang_js_rt_moora_twd(group, state_mask)
    methods = {
        "Proposed W2 PL-VIKOR": {**full, "native_action": baseline["threeway"]["nominal_action"]},
        "W2 PL-TOPSIS": topsis,
        "Chen--Yin 2024 three-way TODIM": chen,
        "Wang--Zhan--Zhang 2023 PL-PT-TWD": wang,
        "Gao 2026 interval 2-tuple TOPSIS--TWD": gao,
        "Cairang--Zhang--He 2026 JS--RT--MOORA PL-TWD": cairang,
    }
    vessels = case["vessels"]
    inspectors = case["inspectors"]
    assessment_rows = []
    planning_rows = []
    method_schedules = {}
    method_threeway = {}
    for method, indices in methods.items():
        tway = three_way_decisions(indices["S"], baseline["losses"])
        result = (
            baseline["schedule_result"]
            if method.startswith("Proposed")
            else schedule_milp(
                vessels,
                inspectors,
                tway["regrets"],
                indices["Q"],
                supports=indices["S"],
                decision_risks=tway["risks"],
                time_limit=30.0,
            )
        )
        if not result.success:
            raise RuntimeError(f"External comparison scheduling failed for {method}: {result.solver}")
        method_schedules[method] = result
        method_threeway[method] = tway
        method_row = planning_metric_row(method, result, tway, indices["Q"], vessels)
        action_idx = result.schedule["action"].map(ACTION_INDEX).to_numpy()
        completion = result.schedule["completion_slot"].fillna(0.0).to_numpy(float)
        ref_support = np.asarray(full["S"])
        ref_priority = np.asarray(full["Q"])
        ref_tway = baseline["threeway"]
        schedulable = result.schedule["action"].to_numpy() != "N"
        method_row.update(
            {
                "reference_total_regret": float(
                    ref_tway["regrets"][np.arange(len(vessels)), action_idx].sum()
                ),
                "reference_missed_risk_exposure": float(ref_support[~schedulable].sum()),
                "reference_priority_coverage": float(
                    ref_support[action_idx == ACTION_INDEX["P"]].sum() / ref_support.sum()
                ),
                "reference_targeted_coverage": float(
                    ref_support[action_idx == ACTION_INDEX["B"]].sum() / ref_support.sum()
                ),
                "reference_nominal_implementation_rate": float(
                    np.mean(
                        result.schedule["action"].to_numpy() == baseline["threeway"]["nominal_action"]
                    )
                ),
                "reference_normalized_risk_weighted_completion": float(
                    ref_priority @ completion / max(ref_priority[schedulable].sum(), 1e-15)
                ),
            }
        )
        planning_rows.append(method_row)
        ranks = descending_ranks(indices["Q"])
        optimized = (
            result.schedule["action"].to_numpy() if result.success else np.full(len(vessels), "--")
        )
        for i, vessel_id in enumerate(vessels["vessel_id"]):
            assessment_rows.append(
                {
                    "method": method,
                    "vessel_id": vessel_id,
                    "S": indices["S"][i],
                    "R": indices["R"][i],
                    "Q": indices["Q"][i],
                    "rank": ranks[i],
                    "native_action": indices["native_action"][i],
                    "common_nominal_action": tway["nominal_action"][i],
                    "optimized_action": optimized[i],
                    "reference_state": bool(state_mask[i]),
                    "reference_state_score": reference_state_score[i],
                }
            )
    assessment = pd.DataFrame(assessment_rows)
    baseline_ranks = descending_ranks(full["Q"])
    top3_base = set(np.argsort(-full["Q"])[:3])
    baseline_nominal = baseline["threeway"]["nominal_action"]
    baseline_optimized = baseline["schedule_result"].schedule["action"].to_numpy()
    summary_rows = []
    for method, indices in methods.items():
        ranks = descending_ranks(indices["Q"])
        tway = method_threeway[method]
        optimized = method_schedules[method].schedule["action"].to_numpy()
        native = np.asarray(indices["native_action"], dtype=object)
        native_is_three_action = np.isin(native, ACTIONS)
        summary_rows.append(
            {
                "reference": "Proposed W2 PL-VIKOR",
                "method": method,
                "kendall_tau": float(kendalltau(baseline_ranks, ranks).statistic),
                "spearman_rho": float(spearmanr(baseline_ranks, ranks).statistic),
                "top_three_overlap": len(top3_base & set(np.argsort(-indices["Q"])[:3])) / 3.0,
                "max_absolute_Q_difference": float(np.max(np.abs(full["Q"] - indices["Q"]))),
                "common_nominal_action_changes": int(np.sum(tway["nominal_action"] != baseline_nominal)),
                "optimized_action_changes": int(np.sum(optimized != baseline_optimized)),
                "native_common_action_agreement": (
                    float(
                        np.mean(
                            native[native_is_three_action]
                            == tway["nominal_action"][native_is_three_action]
                        )
                    )
                    if np.any(native_is_three_action)
                    else np.nan
                ),
            }
        )
    assessment_summary = pd.DataFrame(summary_rows)
    external_planning = pd.DataFrame(planning_rows)

    tway = baseline["threeway"]
    q_vikor = full["Q"]
    s_vikor = full["S"]
    desired_all_priority = np.array(["P"] * len(vessels), dtype=object)
    c1 = greedy_schedule(
        vessels,
        inspectors,
        desired_all_priority,
        tway["regrets"],
        q_vikor,
        binary=True,
        supports=s_vikor,
        decision_risks=tway["risks"],
    )
    c2 = schedule_milp(
        vessels,
        inspectors,
        tway["regrets"],
        q_vikor,
        supports=s_vikor,
        decision_risks=tway["risks"],
        allowed_actions=("P", "N"),
        time_limit=30.0,
    )
    c3 = greedy_schedule(
        vessels,
        inspectors,
        tway["nominal_action"],
        tway["regrets"],
        q_vikor,
        supports=s_vikor,
        decision_risks=tway["risks"],
    )
    c4 = baseline["schedule_result"]
    planning = pd.DataFrame(
        [
            planning_metric_row("C1 risk ranking and greedy scheduling", c1, tway, q_vikor, vessels),
            planning_metric_row("C2 binary inspection MILP", c2, tway, q_vikor, vessels),
            planning_metric_row(
                "C3 three-way classification then greedy repair", c3, tway, q_vikor, vessels
            ),
            planning_metric_row("C4 proposed lexicographic three-way MILP", c4, tway, q_vikor, vessels),
        ]
    )
    return assessment, assessment_summary, external_planning, planning


def run_ablations(case: Mapping[str, object], baseline: Mapping[str, object]) -> pd.DataFrame:
    vessels = case["vessels"]
    inspectors = case["inspectors"]
    base_schedule = baseline["schedule_result"]
    base_q = baseline["vikor"]["Q"]
    base_s = baseline["vikor"]["S"]
    base_actions = base_schedule.schedule["action"].to_numpy()
    base_ranks = descending_ranks(base_q)
    base_nominal = baseline["threeway"]["nominal_action"]
    rows = []

    def add_variant(name: str, result, tway, indices, structural_note: str) -> None:
        qvals = indices["Q"]
        row = planning_metric_row(name, result, tway, qvals, vessels)
        if result.success:
            # Table 16 evaluates each optimized plan under the full decision policy.
            action = result.schedule.action.map(ACTION_INDEX).to_numpy()
            completion = result.schedule.completion_slot.fillna(0).to_numpy(float)
            row["reference_total_regret"] = baseline["threeway"]["regrets"][
                np.arange(len(action)), action
            ].sum()
            row["reference_normalized_risk_weighted_completion"] = (
                base_q @ completion / base_q[action != ACTION_INDEX["N"]].sum()
            )
            row["optimized_action_changes_vs_full"] = int(
                np.sum(result.schedule["action"].to_numpy() != base_actions)
            )
            row["assignment_changes_vs_full"] = int(
                np.sum(
                    result.schedule["inspector"].to_numpy()
                    != base_schedule.schedule["inspector"].to_numpy()
                )
            )
        row["max_absolute_S_change"] = float(np.max(np.abs(indices["S"] - base_s)))
        row["max_absolute_Q_change"] = float(np.max(np.abs(qvals - base_q)))
        row["rank_changes_vs_full"] = int(np.sum(descending_ranks(qvals) != base_ranks))
        row["nominal_action_changes_vs_full"] = int(np.sum(tway["nominal_action"] != base_nominal))
        row["structural_finding"] = structural_note
        rows.append(row)

    add_variant(
        "Full method", base_schedule, baseline["threeway"], baseline["vikor"], "Reference specification"
    )

    a1_core = compute_core(case, equal_expert_weights=True)
    a1 = schedule_milp(
        vessels,
        inspectors,
        a1_core["threeway"]["regrets"],
        a1_core["vikor"]["Q"],
        supports=a1_core["vikor"]["S"],
        decision_risks=a1_core["threeway"]["risks"],
        time_limit=30.0,
    )
    add_variant(
        "A1 equal expert weights",
        a1,
        a1_core["threeway"],
        a1_core["vikor"],
        "Removes consensus-based compatibility weighting",
    )

    group_scores = np.apply_along_axis(plts_score, -1, baseline["group_plts"])
    indices2 = vikor_from_risk(group_scores, baseline["criterion_weights"])
    tway2 = three_way_decisions(indices2["S"], baseline["losses"])
    a2 = schedule_milp(
        vessels,
        inspectors,
        tway2["regrets"],
        indices2["Q"],
        supports=indices2["S"],
        decision_risks=tway2["risks"],
        time_limit=30.0,
    )
    add_variant(
        "A2 expected-score PLTS representation",
        a2,
        tway2,
        indices2,
        "Removes probability dispersion after group aggregation",
    )

    indices3 = vikor_from_risk(group_scores.copy(), baseline["criterion_weights"])
    tway3 = three_way_decisions(indices3["S"], baseline["losses"])
    a3 = schedule_milp(
        vessels,
        inspectors,
        tway3["regrets"],
        indices3["Q"],
        supports=indices3["S"],
        decision_risks=tway3["risks"],
        time_limit=30.0,
    )
    add_variant(
        "A3 first-order endpoint Wasserstein distance",
        a3,
        tway3,
        indices3,
        "Demonstrates the W1 endpoint distribution-collapse property",
    )

    a4_core = compute_core(case, expected_ratio_bwm=True)
    a4 = schedule_milp(
        vessels,
        inspectors,
        a4_core["threeway"]["regrets"],
        a4_core["vikor"]["Q"],
        supports=a4_core["vikor"]["S"],
        decision_risks=a4_core["threeway"]["risks"],
        time_limit=30.0,
    )
    add_variant(
        "A4 expected-ratio BWM",
        a4,
        a4_core["threeway"],
        a4_core["vikor"],
        "Collapses each probabilistic comparison before BWM optimization",
    )

    a5 = schedule_milp(
        vessels,
        inspectors,
        baseline["threeway"]["regrets"],
        base_q,
        supports=base_s,
        decision_risks=baseline["threeway"]["risks"],
        allowed_actions=("P", "N"),
        time_limit=30.0,
    )
    add_variant(
        "A5 remove targeted verification",
        a5,
        baseline["threeway"],
        baseline["vikor"],
        "Restricts the action set to priority inspection and standard processing",
    )

    a6 = greedy_schedule(
        vessels,
        inspectors,
        baseline["threeway"]["nominal_action"],
        baseline["threeway"]["regrets"],
        base_q,
        supports=base_s,
        decision_risks=baseline["threeway"]["risks"],
    )
    add_variant(
        "A6 classification followed by schedule repair",
        a6,
        baseline["threeway"],
        baseline["vikor"],
        "Removes integrated action selection",
    )

    a7 = schedule_milp(
        vessels,
        inspectors,
        baseline["threeway"]["regrets"],
        base_q,
        supports=base_s,
        decision_risks=baseline["threeway"]["risks"],
        use_completion_objective=False,
        time_limit=30.0,
    )
    add_variant(
        "A7 remove third lexicographic objective",
        a7,
        baseline["threeway"],
        baseline["vikor"],
        "Keeps optimal regret and overtime but leaves completion order unprioritized",
    )
    return pd.DataFrame(rows)


def scale_vessel_durations(vessels: pd.DataFrame, factor: float) -> pd.DataFrame:
    changed = vessels.copy()
    for action in ("P", "B"):
        changed[f"duration_{action}"] = np.maximum(
            1, np.rint(changed[f"duration_{action}"] * factor)
        ).astype(int)
    return changed


def alter_window_tightness(vessels: pd.DataFrame, tightness: float) -> pd.DataFrame:
    """Positive values tighten and negative values widen windows."""

    changed = vessels.copy()
    for i, row in changed.iterrows():
        center = 0.5 * (row["earliest_slot"] + row["latest_slot"])
        width = (row["latest_slot"] - row["earliest_slot"]) * (1.0 - tightness)
        earliest = max(0, int(math.floor(center - width / 2)))
        latest = min(24, int(math.ceil(center + width / 2)))
        min_duration = int(
            row["duration_P"] if row["mandatory"] else min(row["duration_P"], row["duration_B"])
        )
        if latest - earliest < min_duration:
            latest = min(24, earliest + min_duration)
            earliest = max(0, latest - min_duration)
        changed.loc[i, "earliest_slot"] = earliest
        changed.loc[i, "latest_slot"] = latest
    return changed


def run_sensitivity(
    case: Mapping[str, object], baseline: Mapping[str, object]
) -> dict[str, pd.DataFrame]:
    vessels = case["vessels"]
    inspectors = case["inspectors"]
    base_tway = baseline["threeway"]
    base_q = baseline["vikor"]["Q"]
    base_actions = baseline["schedule_result"].schedule["action"].to_numpy()
    base_ranks = descending_ranks(base_q)
    outputs: dict[str, pd.DataFrame] = {}

    rows = []
    for value in (0.0, 0.25, 0.50, 0.75, 1.0):
        indices = pl_vikor(baseline["group_plts"], baseline["criterion_weights"], v=value)
        result = schedule_milp(
            vessels,
            inspectors,
            base_tway["regrets"],
            indices["Q"],
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(f"v={value:.2f}", result, base_tway, indices["Q"], vessels)
        row.update(
            {
                "v": value,
                "kendall_tau_Q_vs_baseline": float(
                    kendalltau(base_ranks, descending_ranks(indices["Q"])).statistic
                ),
                "schedule_action_changes": int(
                    np.sum(result.schedule["action"].to_numpy() != base_actions)
                ),
                "nominal_action_changes": 0,
            }
        )
        rows.append(row)
    outputs["vikor"] = pd.DataFrame(rows)

    rows = []
    for loss_key in ("NP", "PN", "BP", "BN"):
        for factor in (0.50, 0.75, 1.00, 1.25, 1.50):
            losses = dict(baseline["losses"])
            losses[loss_key] *= factor
            try:
                tway = three_way_decisions(baseline["vikor"]["S"], losses)
            except ValueError:
                rows.append(
                    {
                        "loss": loss_key,
                        "factor": factor,
                        "valid_loss_order": False,
                        "reason": "Perturbation violates the elicited semantic loss ordering",
                    }
                )
                continue
            result = schedule_milp(
                vessels,
                inspectors,
                tway["regrets"],
                base_q,
                supports=baseline["vikor"]["S"],
                decision_risks=tway["risks"],
                time_limit=20.0,
            )
            row = planning_metric_row(f"{loss_key} x {factor:.2f}", result, tway, base_q, vessels)
            row.update(
                {
                    "loss": loss_key,
                    "factor": factor,
                    "valid_loss_order": True,
                    "alpha": float(tway["alpha"]),
                    "beta": float(tway["beta"]),
                    "nominal_priority_count": int(np.sum(tway["nominal_action"] == "P")),
                    "nominal_targeted_count": int(np.sum(tway["nominal_action"] == "B")),
                    "nominal_standard_count": int(np.sum(tway["nominal_action"] == "N")),
                    "optimized_action_changes_vs_baseline": int(
                        np.sum(result.schedule["action"].to_numpy() != base_actions)
                    ),
                }
            )
            rows.append(row)
    outputs["loss"] = pd.DataFrame(rows)

    rows = []
    for count in (3, 4, 5, 6, 7):
        active = case["inspectors_all"].iloc[:count].reset_index(drop=True)
        result = schedule_milp(
            vessels,
            active,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(f"{count} inspectors", result, base_tway, base_q, vessels)
        row["inspector_count"] = count
        row["all_nominal_decisions_feasible"] = bool(result.metrics.get("total_regret", np.inf) <= 1e-8)
        rows.append(row)
    capacity = pd.DataFrame(rows).sort_values("inspector_count").reset_index(drop=True)
    capacity["marginal_value_of_capacity"] = capacity["total_regret"].shift(1) - capacity["total_regret"]
    outputs["capacity"] = capacity

    rows = []
    for regular_slots in (5, 6, 7, 8, 9):
        changed_inspectors = inspectors.copy()
        changed_inspectors["regular_work_slots"] = regular_slots
        changed_inspectors["max_work_slots"] = np.maximum(
            changed_inspectors["max_work_slots"], changed_inspectors["regular_work_slots"]
        )
        result = schedule_milp(
            vessels,
            changed_inspectors,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(
            f"regular capacity {regular_slots / 2:.1f} h", result, base_tway, base_q, vessels
        )
        row.update(
            {
                "regular_work_slots": regular_slots,
                "regular_work_hours": regular_slots / 2,
                "optimized_action_changes_vs_baseline": int(
                    np.sum(result.schedule["action"].to_numpy() != base_actions)
                    if result.success
                    else -1
                ),
            }
        )
        rows.append(row)
    outputs["regular_capacity"] = pd.DataFrame(rows)

    rows = []
    for epsilon in (1e-8, 1e-6, 1e-4, 1e-2, 5e-2):
        core = compute_core(case, consensus_epsilon=epsilon)
        result = schedule_milp(
            vessels,
            inspectors,
            core["threeway"]["regrets"],
            core["vikor"]["Q"],
            supports=core["vikor"]["S"],
            decision_risks=core["threeway"]["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(
            f"epsilon={epsilon:g}", result, core["threeway"], core["vikor"]["Q"], vessels
        )
        row.update(
            {
                "epsilon": epsilon,
                "max_expert_weight_change": float(
                    np.max(np.abs(core["expert_weights"] - baseline["expert_weights"]))
                ),
                "max_S_change": float(np.max(np.abs(core["vikor"]["S"] - baseline["vikor"]["S"]))),
                "max_Q_change": float(np.max(np.abs(core["vikor"]["Q"] - base_q))),
                "rank_changes": int(np.sum(descending_ranks(core["vikor"]["Q"]) != base_ranks)),
                "action_changes": int(np.sum(result.schedule["action"].to_numpy() != base_actions)),
            }
        )
        rows.append(row)
    outputs["epsilon"] = pd.DataFrame(rows)

    rows = []
    for tolerance in (0.0, 0.05, 0.10, 0.20, 0.50, 1.00):
        result = schedule_milp(
            vessels,
            inspectors,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            regret_tolerance=tolerance,
            time_limit=20.0,
        )
        row = planning_metric_row(
            f"regret tolerance {tolerance:.0%}", result, base_tway, base_q, vessels
        )
        row["regret_tolerance"] = tolerance
        rows.append(row)
    outputs["near_optimal"] = pd.DataFrame(rows)

    rows = []
    for factor in (0.80, 0.90, 1.00, 1.10, 1.20):
        changed = scale_vessel_durations(vessels, factor)
        result = schedule_milp(
            changed,
            inspectors,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(f"duration x {factor:.2f}", result, base_tway, base_q, changed)
        row.update(
            {
                "analysis": "duration",
                "change_percent": round((factor - 1.0) * 100),
                "optimized_action_changes_vs_baseline": int(
                    np.sum(result.schedule["action"].to_numpy() != base_actions)
                    if result.success
                    else -1
                ),
            }
        )
        rows.append(row)
    for tightness in (-0.20, -0.10, 0.0, 0.10, 0.20):
        changed = alter_window_tightness(vessels, tightness)
        result = schedule_milp(
            changed,
            inspectors,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(
            f"window tightness {tightness:+.0%}", result, base_tway, base_q, changed
        )
        row.update(
            {
                "analysis": "window_tightness",
                "change_percent": round(tightness * 100),
                "optimized_action_changes_vs_baseline": int(
                    np.sum(result.schedule["action"].to_numpy() != base_actions)
                    if result.success
                    else -1
                ),
            }
        )
        rows.append(row)
    for action in ("P", "B"):
        for factor in (0.80, 0.90, 1.10, 1.20):
            changed = vessels.copy()
            changed[f"duration_{action}"] = np.maximum(
                1, np.rint(changed[f"duration_{action}"] * factor)
            ).astype(int)
            result = schedule_milp(
                changed,
                inspectors,
                base_tway["regrets"],
                base_q,
                supports=baseline["vikor"]["S"],
                decision_risks=base_tway["risks"],
                time_limit=20.0,
            )
            row = planning_metric_row(
                f"{action} duration x {factor:.2f}", result, base_tway, base_q, changed
            )
            row.update(
                {
                    "analysis": f"duration_{action}",
                    "change_percent": round((factor - 1) * 100),
                    "optimized_action_changes_vs_baseline": int(
                        np.sum(result.schedule["action"].to_numpy() != base_actions)
                    )
                    if result.success
                    else -1,
                }
            )
            rows.append(row)
    for extra in (0, 1, 2, 3):
        changed_inspectors = inspectors.copy()
        changed_inspectors["max_work_slots"] = changed_inspectors["regular_work_slots"] + extra
        result = schedule_milp(
            vessels,
            changed_inspectors,
            base_tway["regrets"],
            base_q,
            supports=baseline["vikor"]["S"],
            decision_risks=base_tway["risks"],
            time_limit=20.0,
        )
        row = planning_metric_row(
            f"overtime allowance {extra} slots", result, base_tway, base_q, vessels
        )
        row.update(
            {
                "analysis": "overtime_limit",
                "change_percent": extra,
                "optimized_action_changes_vs_baseline": int(
                    np.sum(result.schedule["action"].to_numpy() != base_actions)
                )
                if result.success
                else -1,
            }
        )
        rows.append(row)
    restrictive = inspectors.copy()
    restrictive["qualifications"] = restrictive["qualifications"].str.replace(
        ";chemical", "", regex=False
    )
    result = schedule_milp(
        vessels,
        restrictive,
        base_tway["regrets"],
        base_q,
        supports=baseline["vikor"]["S"],
        decision_risks=base_tway["risks"],
        time_limit=20.0,
    )
    row = planning_metric_row("reduced chemical compatibility", result, base_tway, base_q, vessels)
    row.update(
        {
            "analysis": "compatibility",
            "change_percent": -1,
            "optimized_action_changes_vs_baseline": int(
                np.sum(result.schedule["action"].to_numpy() != base_actions)
            )
            if result.success
            else -1,
        }
    )
    rows.append(row)
    outputs["operations"] = pd.DataFrame(rows)

    rows = []
    for j, criterion in enumerate(CRITERIA):
        for factor in (0.80, 0.90, 1.10, 1.20):
            weights = baseline["criterion_weights"].copy()
            weights[j] *= factor
            weights /= weights.sum()
            indices = pl_vikor(baseline["group_plts"], weights, v=0.5)
            tway = three_way_decisions(indices["S"], baseline["losses"])
            result = schedule_milp(
                vessels,
                inspectors,
                tway["regrets"],
                indices["Q"],
                supports=indices["S"],
                decision_risks=tway["risks"],
                time_limit=20.0,
            )
            new_ranks = descending_ranks(indices["Q"])
            row = planning_metric_row(f"{criterion} x {factor:.2f}", result, tway, indices["Q"], vessels)
            row.update(
                {
                    "criterion": criterion,
                    "factor": factor,
                    "kendall_tau": float(kendalltau(base_ranks, new_ranks).statistic),
                    "top_three_overlap": len(
                        set(np.argsort(-base_q)[:3]) & set(np.argsort(-indices["Q"])[:3])
                    )
                    / 3.0,
                    "nominal_action_changes": int(
                        np.sum(tway["nominal_action"] != base_tway["nominal_action"])
                    ),
                    "optimized_action_changes": int(
                        np.sum(result.schedule["action"].to_numpy() != base_actions)
                    ),
                }
            )
            rows.append(row)
    outputs["criteria"] = pd.DataFrame(rows)
    return outputs


def run_leave_one_expert_out(case: Mapping[str, object], baseline: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    base_q = baseline["vikor"]["Q"]
    base_rank = descending_ranks(base_q)
    base_schedule = baseline["schedule_result"].schedule
    for omitted in range(8):
        keep = [k for k in range(8) if k != omitted]
        core = compute_core(case, expert_indices=keep)
        result = schedule_milp(
            case["vessels"],
            case["inspectors"],
            core["threeway"]["regrets"],
            core["vikor"]["Q"],
            supports=core["vikor"]["S"],
            decision_risks=core["threeway"]["risks"],
            time_limit=20.0,
        )
        rows.append(
            {
                "omitted_expert": case["expert_ids"][omitted],
                "feasible": result.success,
                "criteria_weight_L1_change": float(
                    np.abs(core["criterion_weights"] - baseline["criterion_weights"]).sum()
                ),
                "max_absolute_S_change": float(
                    np.max(np.abs(core["vikor"]["S"] - baseline["vikor"]["S"]))
                ),
                "max_absolute_Q_change": float(np.max(np.abs(core["vikor"]["Q"] - base_q))),
                "kendall_tau": float(
                    kendalltau(base_rank, descending_ranks(core["vikor"]["Q"])).statistic
                ),
                "nominal_action_changes": int(
                    np.sum(core["threeway"]["nominal_action"] != baseline["threeway"]["nominal_action"])
                ),
                "optimized_action_changes": int(
                    np.sum(result.schedule["action"].to_numpy() != base_schedule["action"].to_numpy())
                    if result.success
                    else -1
                ),
                "inspector_assignment_changes": int(
                    np.sum(
                        result.schedule["inspector"].to_numpy() != base_schedule["inspector"].to_numpy()
                    )
                    if result.success
                    else -1
                ),
                "total_regret": result.metrics.get("total_regret", np.nan),
                "risk_weighted_completion": result.metrics.get("risk_weighted_completion", np.nan),
                "solver_runtime_seconds": result.solver.get("total_runtime_seconds", np.nan),
            }
        )
    return pd.DataFrame(rows)


def sequential_repair(v, i, tw, q, s, limit):
    """Lower the least costly nonmandatory action until a fixed plan is feasible."""
    actions = tw["nominal_action"].copy()
    actions[v["mandatory"].to_numpy(dtype=bool)] = "P"
    for _ in range(2 * len(v) + 1):
        result = schedule_milp(
            v,
            i,
            tw["regrets"],
            q,
            supports=s,
            decision_risks=tw["risks"],
            force_actions=dict(zip(v.vessel_id, actions)),
            time_limit=limit,
        )
        if result.success or result.solver["stages"][-1]["status_code"] != 2:
            return result
        candidates = []
        for k, act in enumerate(actions):
            if v.iloc[k].mandatory:
                continue
            orig = ACTION_INDEX[act]
            for j in range(orig + 1, 3):
                candidates.append((tw["regrets"][k, j] - tw["regrets"][k, orig], -q[k], k, ACTIONS[j]))
        if not candidates:
            return result
        _, _, k, actions_new = min(candidates)
        actions[k] = actions_new
    raise RuntimeError("Sequential repair did not finish")


def matched(v, i, tw, q, s, limit=30, weighted=True):
    """Evaluate all objectives on the same loss and support scales."""
    change = (np.asarray(ACTIONS)[None, :] != tw["nominal_action"][:, None]).astype(float)
    plans = {"Regret-guided sequential repair": sequential_repair(v, i, tw, q, s, limit)}
    objectives = {"Minimum-change global": change}
    if weighted:
        objectives["Minimum-change then regret"] = 100 * change + tw["regrets"]
    for name, cost in objectives.items():
        plan = schedule_milp(v, i, cost, q, supports=s, decision_risks=tw["risks"], time_limit=limit)
        if plan.success:
            ai = plan.schedule.action.map(ACTION_INDEX).to_numpy()
            plan.metrics["total_regret"] = float(tw["regrets"][np.arange(len(v)), ai].sum())
        plans[name] = plan
    return plans


def bwm_forms(case, base):
    from methods import aggregate_criteria_weights, solve_lp

    ratios = case["ratio_scale"]
    by_support = []
    expected = compute_core(case, expected_ratio_bwm=True)
    residuals = []
    for k, pair in enumerate(case["bwm_inputs"]):
        best, worst = pair["best"], pair["worst"]
        n = len(CRITERIA)
        equations = []
        for j in range(n):
            for probs, a, b in [(pair["abj"][j], best, j), (pair["ajw"][j], j, worst)]:
                for t in ratios[probs > 0]:
                    row = np.zeros(n + 1)
                    row[a] += 1
                    row[b] -= t
                    for sign in [1, -1]:
                        diff = sign * row
                        diff[-1] = -1
                        equations.append(diff)
        opt = solve_lp(
            np.r_[np.zeros(n), 1.0],
            A_ub=equations,
            b_ub=np.zeros(len(equations)),
            A_eq=[np.r_[np.ones(n), 0.0]],
            b_eq=[1.0],
            method="highs",
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        by_support.append(opt.x[:-1])
        residuals.append(
            dict(
                expert=case["expert_ids"][k],
                expected=expected["bwm_rows"].xi.iloc[k],
                support=opt.fun,
                pl_bwm=base["bwm_rows"].xi.iloc[k],
            )
        )
    pair = case["bwm_inputs"][0]
    rows = []
    for method, weights in [
        ("Expected ratio", expected["individual_bwm"]),
        ("Support", np.array(by_support)),
        ("PL-BWM", base["individual_bwm"]),
    ]:
        w = weights[0]
        dev1 = pair["abj"] * abs(w[pair["best"]] - w[:, None] * ratios)
        dev2 = pair["ajw"] * abs(w[:, None] - w[pair["worst"]] * ratios)
        residual = max(dev1.sum(axis=1).max(), dev2.sum(axis=1).max())
        group = aggregate_criteria_weights(weights, base["expert_weights"])
        idx = pl_vikor(base["group_plts"], group)
        tw = three_way_decisions(idx["S"], base["losses"])
        plan = schedule_milp(
            case["vessels"],
            case["inspectors"],
            tw["regrets"],
            idx["Q"],
            supports=idx["S"],
            decision_risks=tw["risks"],
            time_limit=30,
        )
        if not plan.success:
            raise RuntimeError(plan.solver)
        ai = plan.schedule.action.map(ACTION_INDEX).to_numpy()
        rows.append(
            dict(
                method=method,
                residual=residual,
                E1_C7=w[6],
                group_C7=group[6],
                reference_TAR=base["threeway"]["regrets"][np.arange(len(ai)), ai].sum(),
            )
        )
    return pd.DataFrame(residuals), pd.DataFrame(rows)


def dissent(base):
    from methods import aggregate_experts, expert_consensus

    rows = []
    for n, a, b in [(7, 4, 0), (5, 1, 4)]:
        x = np.repeat(np.eye(7)[[a] * n + [b] * (8 - n), None, None, :], 8, axis=2)
        for label, w in [("Equal", np.ones(8) / 8), ("Consensus", expert_consensus(x)[1])]:
            s = pl_vikor(aggregate_experts(x, w), base["criterion_weights"])["S"][0]
            tw = three_way_decisions(np.array([s]), base["losses"])
            act = tw["nominal_action"][0]
            regrets = three_way_decisions(np.array([a, b]) / 6, base["losses"])["regrets"][
                :, ACTION_INDEX[act]
            ]
            rows.append(
                dict(
                    majority=n,
                    weighting=label,
                    minority_weight=w[-1],
                    support=s,
                    action=act,
                    regret_majority=regrets[0],
                    regret_minority=regrets[1],
                )
            )
    return pd.DataFrame(rows)


def dispersion_examples(base):
    """Figure 6. Read reported supports and verify the changes due to C5."""
    rows = []
    for panel in pd.read_csv(DATA / "dispersion.csv").itertuples():
        t = panel.term
        pair = np.zeros((2, 7))
        pair[0, t] = 1
        pair[1, t - 1 : t + 2] = (0.45, 0.10, 0.45)
        # Only C5 changes. Its weighted change is independent of the other criteria.
        for order, supports, risk in [
            ("W1", [panel.W1_both] * 2, [plts_score(p) for p in pair]),
            ("W2", [panel.W2_point, panel.W2_spread], pl_vikor(pair[:, None, :], [1])["S"]),
        ]:
            delta = base["criterion_weights"][4] * (risk[1] - risk[0])
            if abs(supports[1] - supports[0] - delta) > 0.0001:  # two rounded supports
                raise ValueError("Figure 6 support change is inconsistent with C5")
            actions = three_way_decisions(np.array(supports), base["losses"])["nominal_action"]
            for k, form in enumerate(("Point", "Spread")):
                rows.append(dict(boundary=panel.boundary, threshold=base["threeway"][panel.boundary],
                                 distance=order, form=form, support=supports[k], action=actions[k],
                                 C5_mean=plts_score(pair[k]), C5_variance=plts_dispersion(pair[k]),
                                 support_change=k * delta))
    return pd.DataFrame(rows)


def set_schedules(case, base):
    """Section 5.5. Reoptimize within each modified set at v = 0.75."""
    risk = base["vikor"]["criterion_risk"]
    w = base["criterion_weights"]
    old = vikor_from_risk(risk, w, 0.75)["Q"]
    rows, orders = [], []
    for change, matrix, keep in changed_sets(risk):
        if change not in ("Remove V12", "Add V16"):
            continue
        new = vikor_from_risk(matrix, w, 0.75)
        tw = three_way_decisions(new["S"], base["losses"])
        # Optional V16 strictly prefers N, which uses no time. Eliminate its
        # fixed zero-cost action after normalization, without inventing a window.
        if change == "Add V16" and not np.all(tw["regrets"][-1, :2] > 0):
            raise ValueError("Elimination requires N to be strictly optimal for V16")
        v = case["vessels"].loc[keep].reset_index(drop=True)
        n = len(v)
        for scheme, q in [("original", old[keep]), ("renormalized", new["Q"][:n])]:
            plan = schedule_milp(
                v, case["inspectors"], tw["regrets"][:n], q, supports=new["S"][:n],
                decision_risks=tw["risks"][:n], time_limit=30,
            )
            if not plan.success or not all(verify_schedule(v, case["inspectors"], plan.schedule).values()):
                raise RuntimeError((change, scheme, plan.solver))
            for a, priority in zip(plan.schedule.itertuples(), q):
                rows.append(dict(change=change, priorities=scheme, vessel_id=a.vessel_id, Q=priority,
                                 action=a.action, inspector=a.inspector, completion_slot=a.completion_slot))
            if change == "Remove V12":
                # Two one-hour tasks share a two-hour window. Test both feasible orders.
                q6, q11 = q[5], q[10]
                for first, second in [("V06", "V11"), ("V11", "V06")]:
                    total = 2 * q6 + 4 * q11 if first == "V06" else 2 * q11 + 4 * q6
                    orders.append(dict(priorities=scheme, first=first, second=second, Q6=q6,
                                       Q11=q11, weighted_completion_slots=total))
    order = pd.DataFrame(orders)
    cost = order.weighted_completion_slots
    order["optimal"] = cost == order.groupby("priorities").weighted_completion_slots.transform("min")
    return pd.DataFrame(rows), order


def changed_sets(risk):
    for k in range(len(risk)):
        keep = np.arange(len(risk)) != k
        yield f"Remove V{k + 1}", risk[keep], keep
    extra = np.zeros(risk.shape[1])
    extra[4] = 1 / 6
    yield "Add V16", np.vstack([risk, extra]), np.ones(len(risk), dtype=bool)


def set_changes(base):
    risk = base["vikor"]["criterion_risk"]
    w = base["criterion_weights"]
    rows = []
    for pref in (0.5, 0.75):
        old = vikor_from_risk(risk, w, pref)["Q"]
        for change, new, keep in changed_sets(risk):
            q = vikor_from_risk(new, w, pref)["Q"][: keep.sum()]
            ids = np.arange(1, len(risk) + 1)[keep]
            x = old[keep]
            for i, j in zip(*np.triu_indices(len(x), 1)):
                if (q[i] - q[j]) * (x[i] - x[j]) < 0:
                    rows.append(
                        dict(
                            v=pref,
                            change=change,
                            first=ids[i],
                            second=ids[j],
                            old_i=x[i],
                            old_j=x[j],
                            new_i=q[i],
                            new_j=q[j],
                        )
                    )
    return pd.DataFrame(rows)


def run(case, base, task):
    from case import RESULTS_DIR

    if task == "comparisons":
        assessment, summary, external, planning = run_comparisons(case, base)
        v, i, tw = case["vessels"], case["inspectors"], base["threeway"]
        q, s = base["vikor"]["Q"], base["vikor"]["S"]
        extra = matched(v, i, tw, q, s)
        if not all(r.success for r in extra.values()):
            raise RuntimeError("Incomplete planning comparison")
        planning = pd.concat(
            [
                planning,
                pd.DataFrame([planning_metric_row(name, res, tw, q, v) for name, res in extra.items()]),
            ],
            ignore_index=True,
        )
        residuals, forms = bwm_forms(case, base)
        outputs = dict(
            assessment=assessment,
            assessment_summary=summary,
            external_planning=external,
            planning=planning,
            bwm_residuals=residuals,
            bwm_forms=forms,
            disagreement=dissent(base),
            ablation=run_ablations(case, base),
        )
        outputs["dispersion"] = dispersion_examples(base)
    else:
        outputs = run_sensitivity(case, base)
        outputs["leave_one_out"] = run_leave_one_expert_out(case, base)
        outputs["priority_reversals"] = set_changes(base)
        outputs["set_schedules"], outputs["two_task_orders"] = set_schedules(case, base)
        tw = base["threeway"]
        rows = []
        for cap in [0, 1, 2]:
            plan = schedule_milp(
                case["vessels"],
                case["inspectors"],
                tw["regrets"],
                base["vikor"]["Q"],
                supports=base["vikor"]["S"],
                decision_risks=tw["risks"],
                max_total_overtime=cap,
                time_limit=30,
            )
            stage = plan.solver["stages"][-1]
            row = dict(cap=cap, status=stage["message"], **plan.metrics)
            if plan.success:
                original = base["schedule_result"]
                row["regret_increase_pct"] = 100 * (
                    plan.metrics["total_regret"] / original.metrics["total_regret"] - 1
                )
                row["changes"] = ", ".join(
                    f"{v}: {a} to {b}" for v, a, b in zip(
                        plan.schedule.vessel_id, original.schedule.action, plan.schedule.action
                    ) if a != b
                )
            elif stage["status_code"] != 2:
                raise RuntimeError(stage["message"])
            rows.append(row)
        outputs["overtime_frontier"] = pd.DataFrame(rows)
    for label, df in outputs.items():
        df.to_csv(RESULTS_DIR / f"{label}.csv", index=False)
