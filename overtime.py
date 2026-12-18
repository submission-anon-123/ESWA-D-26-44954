"""Overtime-constrained integer-cap frontier on the original 192 planning instances.

Each comparator is evaluated at its own realized overtime. Integrated planning
receives the identical total overtime ceiling, without changing any other input.
No observation outcomes enter the frontier optimization or budget selection.
"""

import json
import time

import numpy as np
import pandas as pd
from methods import schedule_milp, three_way_decisions, verify_schedule

ACTIONS = np.array(["P", "B", "N"])


def write_json(p, obj):
    p.write_text(
        json.dumps(
            obj,
            indent=2,
            default=lambda x: (
                x.item()
                if isinstance(x, np.generic)
                else x.tolist()
                if isinstance(x, np.ndarray)
                else str(x)
            ),
        )
    )


def metric(v, i, schedule, regrets, q):
    a = schedule.action.to_numpy()
    ix = np.array([np.flatnonzero(ACTIONS == z)[0] for z in a])
    comp = schedule.completion_slot.fillna(0).to_numpy(float)
    work = schedule.groupby("inspector").duration_slots.sum()
    return dict(
        tar=float(regrets[np.arange(len(v)), ix].sum()),
        ot=float(
            sum(max(0, work.get(z.inspector_id, 0) - z.regular_work_slots) for z in i.itertuples())
        ),
        nrwc=float(q @ comp / max(q[a != "N"].sum(), 1e-15)),
        p_count=int((a == "P").sum()),
        b_count=int((a == "B").sum()),
        n_count=int((a == "N").sum()),
    )


def frontier(R, rng):
    OUT = R / "equal_overtime"
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    instances = json.loads((R / "planning_instances.json").read_text())
    original = pd.read_csv(R / "planning_runs.csv")
    schedules = pd.read_csv(R / "planning_schedules.csv", keep_default_na=False)
    losses = json.loads((R / "assessment_configuration.json").read_text())["losses"]
    rows = []
    all_schedules = []
    solver = []
    solved = 0
    reused = 0
    for k, op in enumerate(instances):
        batch = op["batch"]
        v = pd.DataFrame(op["vessels"])
        i = pd.DataFrame(op["inspectors"])
        h = (
            schedules[(schedules.batch == batch) & (schedules.method == "Integrated")]
            .set_index("vessel_id")
            .loc[v.vessel_id]
            .reset_index()
        )
        for c in ["start_slot", "completion_slot"]:
            h[c] = pd.to_numeric(h[c], errors="coerce")
        s = h.S.to_numpy()
        q = h.Q.to_numpy()
        tw = three_way_decisions(s, losses)
        base = original[(original.batch == batch) & (original.method == "Integrated")].iloc[0]
        hard = int((i.max_work_slots - i.regular_work_slots).sum())
        # Every integer cap is evaluated. Nonbinding caps can reuse a certified optimum.
        for cap in range(hard + 1):
            if cap >= int(round(base.ot)):
                schedule = h[
                    [
                        "vessel_id",
                        "action",
                        "inspector",
                        "start_slot",
                        "completion_slot",
                        "duration_slots",
                        "mandatory",
                    ]
                ].copy()
                status = dict(
                    reused_original_optimum=True,
                    reason="Unrestricted lexicographic optimum satisfies this ceiling",
                )
                reused += 1
            else:
                # Overtime is measured in whole slots. Avoid fractional residuals in the stage-three bound.
                limit = 5.0
                res = schedule_milp(
                    v,
                    i,
                    tw["regrets"],
                    q,
                    supports=s,
                    decision_risks=tw["risks"],
                    max_total_overtime=cap,
                    time_limit=limit,
                    mip_tolerance=1e-9,
                )
                attempts = [
                    dict(
                        time_limit=limit,
                        presolve=True,
                        mip_tolerance=1e-9,
                        success=res.success,
                        solver=res.solver,
                    )
                ]
                if not res.success:
                    # Retry without presolve while preserving the model and tolerance.
                    limit = 30.0
                    res = schedule_milp(
                        v,
                        i,
                        tw["regrets"],
                        q,
                        supports=s,
                        decision_risks=tw["risks"],
                        max_total_overtime=cap,
                        time_limit=limit,
                        presolve=False,
                        mip_tolerance=1e-9,
                    )
                    attempts.append(
                        dict(
                            time_limit=limit,
                            presolve=False,
                            mip_tolerance=1e-9,
                            success=res.success,
                            solver=res.solver,
                        )
                    )
                assert res.success, (batch, cap, attempts)
                schedule = res.schedule
                status = dict(reused_original_optimum=False, attempts=attempts)
                solved += 1
            checks = verify_schedule(v, i, schedule)
            assert all(checks.values()), (batch, cap, checks)
            m = metric(v, i, schedule, tw["regrets"], q)
            assert m["ot"] <= cap + 1e-7
            row = dict(batch=batch, cohort=int(batch.split("_")[0]), profile=op["profile"], cap=cap, **m)
            rows.append(row)
            solver.append(dict(batch=batch, cap=cap, **status))
            for z in schedule.to_dict("records"):
                all_schedules.append(dict(batch=batch, cap=cap, **z))
        if (k + 1) % 24 == 0:
            pd.DataFrame(rows).to_csv(OUT / "frontier_runs.csv", index=False)
            write_json(OUT / "solver_records.json", solver)
            print(
                f"{k + 1}/{len(instances)} instances, {solved} solves, {reused} nonbinding-cap certificates",
                flush=True,
            )
    frontier = pd.DataFrame(rows)
    frontier.to_csv(OUT / "frontier_runs.csv", index=False)
    pd.DataFrame(all_schedules).to_csv(OUT / "frontier_schedules.csv", index=False)
    write_json(OUT / "solver_records.json", solver)
    paired = []
    for z in original.loc[original.method != "Integrated"].itertuples():
        point = frontier[(frontier.batch == z.batch) & (frontier.cap == int(round(z.ot)))].iloc[0]
        assert point.tar <= z.tar + 1e-6, (z.batch, z.method, point.tar, z.tar)
        paired.append(
            dict(
                batch=z.batch,
                cohort=z.cohort,
                profile=z.profile,
                comparator=z.method,
                cap=int(round(z.ot)),
                reference_tar=z.tar,
                integrated_tar=point.tar,
                reference_ot=z.ot,
                integrated_ot=point.ot,
                reference_nrwc=z.nrwc,
                integrated_nrwc=point.nrwc,
                tar_difference=z.tar - point.tar,
            )
        )
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "matched_runs.csv", index=False)
    summ = []
    for method, g in paired.groupby("comparator"):
        delta = g.groupby("cohort").tar_difference.mean().to_numpy()
        boots = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(2000)])
        summ.append(
            dict(
                comparator=method,
                instances=len(g),
                mean_cap=g.cap.mean(),
                reference_tar=g.reference_tar.mean(),
                integrated_tar=g.integrated_tar.mean(),
                reduction_pct=100 * (1 - g.integrated_tar.mean() / g.reference_tar.mean()),
                reference_ot=g.reference_ot.mean(),
                integrated_ot=g.integrated_ot.mean(),
                tar_difference=g.tar_difference.mean(),
                ci_low=np.quantile(boots, 0.025),
                ci_high=np.quantile(boots, 0.975),
                strict_improvements=int((g.tar_difference > 1e-6).sum()),
                ties=int((abs(g.tar_difference) <= 1e-6).sum()),
                worse=int((g.tar_difference < -1e-6).sum()),
            )
        )
    pd.DataFrame(summ).to_csv(OUT / "matched_summary.csv", index=False)
    allowances = [0, 0.05, 0.1, 0.2, 0.5]
    relaxed = []
    for theta in allowances:
        for op in instances:
            batch = op["batch"]
            b = original[(original.batch == batch) & (original.method == "Integrated")].iloc[0]
            points = frontier[frontier.batch == batch]
            # Original numerical tolerance also governs zero-regret instances.
            tol = max(1e-8, 1e-7 * max(1, abs(b.tar)))
            eligible = points[points.tar <= b.tar * (1 + theta) + tol]
            assert len(eligible) > 0
            p = eligible.sort_values(["ot", "tar", "nrwc", "cap"]).iloc[0]
            relaxed.append(
                dict(
                    theta=theta,
                    batch=batch,
                    cohort=b.cohort,
                    profile=b.profile,
                    tar=p.tar,
                    ot=p.ot,
                    cap=p.cap,
                    nrwc=p.nrwc,
                    p_count=p.p_count,
                    b_count=p.b_count,
                    n_count=p.n_count,
                    base_tar=b.tar,
                    base_ot=b.ot,
                    ot_saved=b.ot - p.ot,
                )
            )
    relaxed = pd.DataFrame(relaxed)
    relaxed.to_csv(OUT / "regret_allowance_runs.csv", index=False)
    relsummary = relaxed.groupby("theta").agg(
        instances=("batch", "size"),
        tar=("tar", "mean"),
        ot=("ot", "mean"),
        nrwc=("nrwc", "mean"),
        mean_ot_saved=("ot_saved", "mean"),
        instances_saving_ot=("ot_saved", lambda x: int((x > 1e-7).sum())),
        p_count=("p_count", "mean"),
        b_count=("b_count", "mean"),
    )
    relsummary.to_csv(OUT / "regret_allowance_summary.csv")
    write_json(
        OUT / "configuration.json",
        dict(
            instances=len(instances),
            integer_cap_points=len(frontier),
            new_lexicographic_solves=solved,
            reused_nonbinding_optima=reused,
            comparison="Each comparator retains its original plan. Integrated planning is reoptimized with sum_k o_k <= the comparator realized total overtime.",
            unchanged="candidate sets, assessments, losses, qualifications, availability, durations, regular capacity and individual hard capacity",
            allowances=allowances,
            zero_regret_handling="Original numerical tolerance only",
            bootstrap_replicates=2000,
            bootstrap_unit="Resource profiles averaged within each empirical cohort",
            elapsed_seconds=time.perf_counter() - started,
        ),
    )
    print(pd.DataFrame(summ).to_string(index=False), flush=True)
    print(relsummary.to_string(), flush=True)
