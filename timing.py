"""Matched construction comparison and controlled scaling benchmarks."""

from time import perf_counter

import numpy as np
import pandas as pd
from case import DATA, RESULTS_DIR, write_json
from methods import schedule_milp, verify_schedule

configs = ["reference", "polar", "center", "limited", "universal", "scarce", "ample", "combined"]


def inputs(case, n, c):
    b = n // 15
    v = pd.concat([case["vessels"]] * b, ignore_index=True)
    i = pd.concat([case["inspectors"]] * b, ignore_index=True)
    v.vessel_id = ["S" + str(x + 1) for x in range(n)]
    i.inspector_id = ["J" + str(x + 1) for x in range(len(i))]
    a = v.earliest_slot.copy()
    z = v.latest_slot.copy()
    w = z - a
    if c == "polar":
        v.earliest_slot = np.where(a + z <= 24, 0, 24 - w)
    if c in ("center", "combined"):
        v.earliest_slot = (24 - w) // 2
    v.latest_slot = v.earliest_slot + w
    if c in ("limited", "combined"):
        i.loc[i.index % 5 >= 2, "qualifications"] = np.tile(["general", "general", "general;cargo"], b)
    if c == "universal":
        i.qualifications = "general;chemical;engine;cargo"
    if c in ("scarce", "combined"):
        i.max_work_slots = np.tile([8, 7, 7, 7, 7], b)
    if c == "ample":
        i.max_work_slots = 11
    assert (
        np.all(v.latest_slot - v.earliest_slot == w) and (i.max_work_slots >= i.regular_work_slots).all()
    )
    assert (i.max_work_slots <= i.availability_end - i.availability_start).all()
    return v, i


def diagnostics(v, i):
    a, z = v.earliest_slot.to_numpy(), v.latest_slot.to_numpy()
    intersect = np.minimum(z[:, None], z) - np.maximum(a[:, None], a)
    pairs = intersect[np.triu_indices(len(v), 1)]
    qual = np.array([[s in t.split(";") for t in i.qualifications] for s in v.requirement_P])
    return dict(
        overlap=float((pairs > 0).mean()),
        qualified=float(qual.mean()),
        capacity=int(i.max_work_slots.sum()),
        inspectors=len(i),
    )


def run(case, base, quick=False):
    """Solve each distinct timing setting once with the archived objective coefficients."""
    sizes = [15, 30] if quick else [15, 30, 45, 60, 90, 120]
    jobs = [
        (n, "reference", builder)
        for n in sizes
        for builder in (["original", "indexed"] if n <= 45 else ["indexed"])
    ]
    jobs += [(n, c, "indexed") for n in (30, 60) if n in sizes for c in configs[1:]]
    rows = []
    stages = {}
    dec = base["threeway"]
    # Tiny floating-point differences in weights can alter the branch-and-bound path.
    # Keep the timing inputs identical across systems and check them against the case.
    coeff = pd.read_csv(DATA / "timing_coefficients.csv", dtype=str).set_index(
        "vessel_id", verify_integrity=True
    )
    fixed = (
        coeff.loc[
            case["vessels"].vessel_id, ["Q", "regret_priority", "regret_targeted", "regret_standard"]
        ]
        .map(float)
        .to_numpy()
    )
    computed = np.column_stack([base["vikor"]["Q"], dec["regrets"]])
    if len(coeff) != len(computed) or not np.allclose(fixed, computed, atol=1e-12, rtol=0):
        raise ValueError("Timing coefficients disagree with the numerical case")
    for n, c, builder in jobs:
        v, i = inputs(case, n, c)
        b = n // 15
        r = np.tile(fixed[:, 1:], (b, 1))
        risks = np.tile(dec["risks"], (b, 1))
        s = np.tile(base["vikor"]["S"], b)
        q = np.tile(fixed[:, 0], b)
        start = perf_counter()
        result = schedule_milp(
            v, i, r, q, supports=s, decision_risks=risks, time_limit=30, indexed=builder == "indexed"
        )
        elapsed = perf_counter() - start
        if result.success and not all(verify_schedule(v, i, result.schedule).values()):
            raise RuntimeError("Schedule verification failed")
        meta = result.solver
        records = meta["stages"]
        # Exclude constraint checks and wrapper setup from the reported total.
        build = elapsed - sum(a["stage_seconds"] for a in records)
        solve = sum(a["runtime_seconds"] for a in records)
        last = records[-1]
        if last["status_code"] not in (0, 1):
            raise RuntimeError(last["message"])
        tag = f"{n}_{c}_{builder}"
        stages[tag] = records
        gap = last["mip_gap"]
        rows.append(
            dict(
                vessels=n,
                setting=c,
                builder=builder,
                **diagnostics(v, i),
                variables=meta["variables"],
                constraints=meta["constraints"],
                build_s=build,
                solve_s=solve,
                total_s=build + solve,
                status="Optimal" if result.success else "Time limit",
                stage=len(records),
                gap_pct=None if gap is None else 100 * gap,
                TAR=records[0]["objective"],
                lower_bound=records[0]["lower_bound"],
            )
        )
        print(tag, rows[-1]["status"], f"{build + solve:.3f} s", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "timings.csv", index=False)
    write_json(RESULTS_DIR / "timing_stages.json", stages)
    plot = out[(out.setting == "reference") & (out.builder == "indexed") & (out.vessels <= 45)]
    plot[["vessels", "build_s", "solve_s", "status", "stage"]].to_csv(
        RESULTS_DIR / "figure10.csv", index=False
    )
