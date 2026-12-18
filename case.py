"""Read fixed input tables and solve the 15-vessel case."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from methods import (
    aggregate_criteria_weights,
    aggregate_experts,
    expected_ratio,
    expert_consensus,
    local_consensus,
    pl_vikor,
    plts_dispersion,
    plts_score,
    schedule_milp,
    solve_bwm,
    solve_pl_bwm,
    three_way_decisions,
    validate_loss_order,
    verify_schedule,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ACTION_NAMES = {"P": "Priority inspection", "B": "Targeted verification", "N": "Standard processing"}
CRITERIA = [f"C{i}" for i in range(1, 9)]


def load_case():
    """Assemble arrays by identifiers, independently of CSV row order."""

    def table(name):
        return pd.read_csv(DATA / (name + ".csv"), dtype=str, keep_default_na=False)

    def ordered(name, key, identifiers):
        data = table(name).set_index(key, verify_integrity=True)
        if set(data.index) != set(identifiers):
            raise ValueError(f"Missing or unexpected {key} in {name}")
        return data.loc[identifiers].reset_index()

    def masses(df, labels, levels, terms):
        expected = pd.MultiIndex.from_product(levels, names=labels)
        frame = df.set_index(labels, verify_integrity=True)
        if len(frame) != len(expected) or len(expected.difference(frame.index)):
            raise ValueError(f"Missing or unexpected rows for {labels}")
        # Parse the original decimal strings at full floating-point precision.
        values = frame.loc[expected, [f"p{n}" for n in terms]].map(float).to_numpy(float)
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(f"Invalid probabilities for {labels}")
        return values.reshape(*(len(level) for level in levels), len(terms))

    vessels = [f"V{i:02d}" for i in range(1, 16)]
    experts = [f"E{i}" for i in range(1, 9)]
    staff = [f"I{i}" for i in range(1, 8)]
    v = ordered("vessels", "vessel_id", vessels)
    i = ordered("inspectors", "inspector_id", staff)
    criteria = ordered("criteria", "criterion", CRITERIA)
    for frame, fields in [
        (v, ["earliest_slot", "latest_slot", "duration_P", "duration_B"]),
        (i, ["availability_start", "availability_end", "regular_work_slots", "max_work_slots"]),
    ]:
        for field in fields:
            frame[field] = frame[field].astype(int)
    if not v.mandatory.isin(["True", "False"]).all():
        raise ValueError("Invalid mandatory flag")
    v["mandatory"] = v.mandatory.eq("True")
    a = masses(
        table("expert_assessments"),
        ["expert_id", "vessel_id", "criterion"],
        [experts, vessels, CRITERIA],
        range(7),
    )
    pairs = table("bwm_comparisons")
    p = masses(
        pairs,
        ["expert_id", "comparison", "criterion"],
        [experts, ["best_to_other", "other_to_worst"], CRITERIA],
        range(1, 10),
    )
    bwm = []
    for expert, prob in zip(experts, p):
        selection = pairs[pairs.expert_id == expert]
        best, worst = [
            CRITERIA.index(selection[col].unique().item())
            for col in ["best_criterion", "worst_criterion"]
        ]
        if best == worst or not np.array_equal(prob[0, worst], prob[1, best]):
            raise ValueError(f"Inconsistent best-worst comparison for {expert}")
        bwm.append(dict(best=best, worst=worst, abj=prob[0], ajw=prob[1]))
    losses = ["PN", "BP", "BN", "NP"]
    loss = masses(table("loss_assessments"), ["expert_id", "loss"], [experts, losses], range(7))
    return dict(
        vessels=v,
        inspectors_all=i,
        inspectors=i.iloc[:5].copy(),
        expert_ids=experts,
        assessments=a,
        bwm_inputs=bwm,
        loss_assessments=loss,
        loss_keys=losses,
        ratio_scale=np.arange(1.0, 10.0),
        definitions=criteria.definition.tolist(),
    )


def to_builtin(value):
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload: Mapping) -> None:
    path.write_text(json.dumps(to_builtin(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def compute_core(
    case: Mapping[str, object],
    *,
    expert_indices: Sequence[int] | None = None,
    equal_expert_weights: bool = False,
    v: float = 0.5,
    consensus_epsilon: float = 1e-6,
    expected_ratio_bwm: bool = False,
) -> dict[str, object]:
    all_indices = np.arange(len(case["expert_ids"]))
    idx = all_indices if expert_indices is None else np.asarray(expert_indices, dtype=int)
    assessments = case["assessments"][idx]
    consensus, consensus_weights, similarity = expert_consensus(assessments, epsilon=consensus_epsilon)
    criterion_consensus, vessel_consensus = local_consensus(assessments)
    expert_weights = np.full(len(idx), 1.0 / len(idx)) if equal_expert_weights else consensus_weights
    group = aggregate_experts(assessments, expert_weights)

    individual_bwm = []
    bwm_rows = []
    for local_k, original_k in enumerate(idx):
        entry = case["bwm_inputs"][original_k]
        if expected_ratio_bwm:
            abj = np.array([expected_ratio(p, case["ratio_scale"]) for p in entry["abj"]])
            ajw = np.array([expected_ratio(p, case["ratio_scale"]) for p in entry["ajw"]])
            result = solve_bwm(entry["best"], entry["worst"], abj, ajw)
        else:
            result = solve_pl_bwm(
                entry["best"], entry["worst"], entry["abj"], entry["ajw"], case["ratio_scale"]
            )
        individual_bwm.append(result.weights)
        bwm_rows.append(
            {
                "expert_id": case["expert_ids"][original_k],
                "best_criterion": CRITERIA[entry["best"]],
                "worst_criterion": CRITERIA[entry["worst"]],
                "xi": result.xi,
                "variables": result.variables,
                "constraints": result.constraints,
                **{criterion: result.weights[j] for j, criterion in enumerate(CRITERIA)},
            }
        )
    individual_bwm = np.asarray(individual_bwm)
    criterion_weights = aggregate_criteria_weights(individual_bwm, expert_weights)

    loss_assessments = case["loss_assessments"][idx]
    group_loss_plts = np.tensordot(expert_weights, loss_assessments, axes=(0, 0))
    losses = {"PP": 0.0, "NN": 0.0}
    for j, key in enumerate(case["loss_keys"]):
        losses[key] = plts_score(group_loss_plts[j])
    validate_loss_order(losses)

    vikor = pl_vikor(group, criterion_weights, v=v)
    threeway = three_way_decisions(vikor["S"], losses)
    return {
        "expert_indices": idx,
        "consensus": consensus,
        "expert_weights": expert_weights,
        "similarity": similarity,
        "criterion_consensus": criterion_consensus,
        "vessel_consensus": vessel_consensus,
        "group_consensus": float(np.mean(consensus)),
        "group_plts": group,
        "bwm_rows": pd.DataFrame(bwm_rows),
        "individual_bwm": individual_bwm,
        "criterion_weights": criterion_weights,
        "group_loss_plts": group_loss_plts,
        "losses": losses,
        "vikor": vikor,
        "threeway": threeway,
    }


def run_baseline(case: Mapping[str, object]) -> dict[str, object]:
    core = compute_core(case)
    schedule = schedule_milp(
        case["vessels"],
        case["inspectors"],
        core["threeway"]["regrets"],
        core["vikor"]["Q"],
        supports=core["vikor"]["S"],
        decision_risks=core["threeway"]["risks"],
        time_limit=30.0,
    )
    if not schedule.success:
        raise RuntimeError(f"Baseline scheduling model failed: {schedule.solver}")
    checks = verify_schedule(case["vessels"], case["inspectors"], schedule.schedule)
    if not all(checks.values()):
        raise RuntimeError(f"Independent baseline schedule checks failed: {checks}")
    core["schedule_result"] = schedule
    core["schedule_checks"] = checks
    return core


def descending_ranks(values: Sequence[float]) -> np.ndarray:
    order = np.argsort(-np.asarray(values), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def baseline_tables(
    case: Mapping[str, object], baseline: Mapping[str, object]
) -> dict[str, pd.DataFrame]:
    assessments = case["assessments"]
    expert_dispersion = np.mean(
        [[plts_dispersion(assessments[k, i, j]) for i in range(15) for j in range(8)] for k in range(8)],
        axis=1,
    )
    expert_extremity = np.mean(
        [
            [abs(plts_score(assessments[k, i, j]) - 0.5) for i in range(15) for j in range(8)]
            for k in range(8)
        ],
        axis=1,
    )
    expert_df = pd.DataFrame(
        {
            "expert_id": case["expert_ids"],
            "consensus_degree": baseline["consensus"],
            "expert_weight": baseline["expert_weights"],
            "mean_plts_dispersion": expert_dispersion,
            "mean_score_extremity": expert_extremity,
        }
    )
    similarity_df = pd.DataFrame(
        baseline["similarity"], index=case["expert_ids"], columns=case["expert_ids"]
    )
    similarity_df.index.name = "expert_id"

    criteria_df = pd.DataFrame(
        {
            "criterion": CRITERIA,
            "definition": case["definitions"],
            "group_weight": baseline["criterion_weights"],
            "rank": descending_ranks(baseline["criterion_weights"]),
            "local_consensus": baseline["criterion_consensus"],
        }
    )
    bwm_df = baseline["bwm_rows"].copy()
    group_row = {"expert_id": "Group", "best_criterion": "", "worst_criterion": "", "xi": np.nan}
    group_row.update(
        {criterion: baseline["criterion_weights"][j] for j, criterion in enumerate(CRITERIA)}
    )
    bwm_df = pd.concat([bwm_df, pd.DataFrame([group_row])], ignore_index=True)

    group_rows = []
    for i, vessel_id in enumerate(case["vessels"]["vessel_id"]):
        for j, criterion in enumerate(CRITERIA):
            p = baseline["group_plts"][i, j]
            group_rows.append(
                {
                    "vessel_id": vessel_id,
                    "criterion": criterion,
                    **{f"p{ell}": p[ell] for ell in range(7)},
                    "score": plts_score(p),
                    "dispersion": plts_dispersion(p),
                    "risk_position": baseline["vikor"]["criterion_risk"][i, j],
                }
            )
    group_df = pd.DataFrame(group_rows)

    schedule = baseline["schedule_result"].schedule.copy()
    threeway = baseline["threeway"]
    vikor = baseline["vikor"]
    vessel_df = case["vessels"][["vessel_id", "mandatory"]].copy()
    vessel_df["S"] = vikor["S"]
    vessel_df["R"] = vikor["R"]
    vessel_df["Q"] = vikor["Q"]
    vessel_df["vikor_rank"] = descending_ranks(vikor["Q"])
    vessel_df["critical_criterion"] = [CRITERIA[j] for j in vikor["critical_criterion"]]
    vessel_df["mean_plts_dispersion"] = vikor["criterion_dispersion"].mean(axis=1)
    vessel_df["local_consensus"] = baseline["vessel_consensus"]
    vessel_df["risk_priority"] = threeway["risks"][:, 0]
    vessel_df["risk_targeted"] = threeway["risks"][:, 1]
    vessel_df["risk_standard"] = threeway["risks"][:, 2]
    vessel_df["regret_priority"] = threeway["regrets"][:, 0]
    vessel_df["regret_targeted"] = threeway["regrets"][:, 1]
    vessel_df["regret_standard"] = threeway["regrets"][:, 2]
    vessel_df["nominal_action"] = threeway["nominal_action"]
    vessel_df = vessel_df.merge(
        schedule[["vessel_id", "action"]].rename(columns={"action": "optimized_action"}), on="vessel_id"
    )
    vessel_df["action_changed"] = vessel_df["nominal_action"] != vessel_df["optimized_action"]
    vessel_df["change_cause"] = np.where(
        vessel_df["mandatory"] & (vessel_df["nominal_action"] != "P"),
        "mandatory_policy_override",
        np.where(vessel_df["action_changed"], "capacity_window_or_compatibility", "none"),
    )

    action_regret_df = vessel_df[
        [
            "vessel_id",
            "S",
            "nominal_action",
            "risk_priority",
            "risk_targeted",
            "risk_standard",
            "regret_priority",
            "regret_targeted",
            "regret_standard",
            "optimized_action",
        ]
    ].copy()
    schedule_df = schedule.merge(
        vessel_df[
            [
                "vessel_id",
                "Q",
                "vikor_rank",
                "nominal_action",
                "action_changed",
                "regret_priority",
                "regret_targeted",
                "regret_standard",
            ]
        ],
        on="vessel_id",
    )
    schedule_df = schedule_df.merge(
        case["vessels"][["vessel_id", "latest_slot", "earliest_slot", "duration_P", "duration_B"]],
        on="vessel_id",
        how="left",
    )
    schedule_df["action_regret"] = [
        vessel_df.set_index("vessel_id").loc[
            row.vessel_id, f"regret_{ {'P': 'priority', 'B': 'targeted', 'N': 'standard'}[row.action] }"
        ]
        for row in schedule_df.itertuples()
    ]
    schedule_df["start_hour"] = schedule_df["start_slot"] * 0.5
    schedule_df["completion_hour"] = schedule_df["completion_slot"] * 0.5
    schedule_df["duration_hours"] = schedule_df["duration_slots"] * 0.5
    schedule_df["deadline_hour"] = schedule_df["latest_slot"] * 0.5
    schedule_df["window_slack_hours"] = np.where(
        schedule_df["action"] == "N",
        np.nan,
        (schedule_df["latest_slot"] - schedule_df["completion_slot"]) * 0.5,
    )
    schedule_df["action_name"] = schedule_df["action"].map(ACTION_NAMES)

    return {
        "expert": expert_df,
        "similarity": similarity_df,
        "criteria": criteria_df,
        "bwm": bwm_df,
        "group_plts": group_df,
        "vessels": vessel_df,
        "action_regrets": action_regret_df,
        "schedule": schedule_df,
        "utilization": baseline["schedule_result"].utilization.copy(),
    }


def save_baseline_outputs(
    case: Mapping[str, object], baseline: Mapping[str, object], tables: Mapping[str, pd.DataFrame]
) -> None:
    tables["expert"].to_csv(RESULTS_DIR / "expert_weights.csv", index=False)
    tables["similarity"].to_csv(RESULTS_DIR / "expert_pairwise_similarity.csv")
    tables["criteria"].to_csv(RESULTS_DIR / "criteria_weights.csv", index=False)
    tables["bwm"].to_csv(RESULTS_DIR / "bwm_individual_weights.csv", index=False)
    tables["group_plts"].to_csv(RESULTS_DIR / "group_plts.csv", index=False)
    tables["vessels"].to_csv(RESULTS_DIR / "vessel_indices_actions.csv", index=False)
    tables["action_regrets"].to_csv(RESULTS_DIR / "action_regrets.csv", index=False)
    tables["schedule"].to_csv(RESULTS_DIR / "schedule.csv", index=False)
    tables["utilization"].to_csv(RESULTS_DIR / "inspector_utilization.csv", index=False)
    write_json(
        RESULTS_DIR / "loss_thresholds.json",
        {
            "losses": baseline["losses"],
            "alpha": float(baseline["threeway"]["alpha"]),
            "beta": float(baseline["threeway"]["beta"]),
            "loss_order_validated": True,
            "interpretation": "S represents normalized risk support.",
        },
    )
    write_json(
        RESULTS_DIR / "solver_metadata.json",
        {
            **baseline["schedule_result"].solver,
            "lexicographic_objectives": [
                "total_action_regret",
                "total_overtime_slots",
                "risk_weighted_completion_slot",
            ],
            "objective_values": baseline["schedule_result"].metrics,
            "independent_feasibility_checks": baseline["schedule_checks"],
            "time_unit": "half-hour slot",
        },
    )
