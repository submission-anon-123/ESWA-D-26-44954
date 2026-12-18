"""USCG assessment and planning with the fixed public cohort and task inputs."""

import hashlib
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from case import DATA, RESULTS_DIR, ROOT
from methods import (
    greedy_schedule,
    pl_vikor,
    schedule_milp,
    three_way_decisions,
    verify_schedule,
)
from scipy.stats import spearmanr

OUT = RESULTS_DIR / "uscg"
COMMIT = "3791a9e0371dd4c6c54bf3eca057fa6c78f9d35f"
CRITERIA = ["C1", "C5", "C6"]
ACTIONS = np.array(["P", "B", "N"])


def dump(name, obj):
    (OUT / name).write_text(
        json.dumps(
            obj,
            indent=2,
            default=lambda x: (
                x.tolist()
                if isinstance(x, np.ndarray)
                else x.item()
                if isinstance(x, np.generic)
                else str(x)
            ),
        )
    )


DIGESTS = {
    "deficiencies.parquet": "9135183f73a6ec037090836668155f7dd25d4fd4de3e7f85e128d3fb43ed845c",
    "operational_controls.parquet": "030f2aaba5c04db8e8768aee7031f93383c28320da7ea4a41372ddcdb44aedd0",
    "uscg_psc_inspections.parquet": "b7bc882ee2745fe5d68be59388d8e926d8f68dbd0ec9c2f2594b18cae75be03b",
}


def public_table(name):
    """Read a verified local copy, or retrieve the pinned public file on first use."""
    path = ROOT / "public_data" / name
    if not path.is_file():
        url = f"https://raw.githubusercontent.com/Webb-Institute/psc-inspection-dataset/{COMMIT}/data/output/psc-uscg/{name}"
        with urlopen(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return pd.read_parquet(path)


def audit():
    d = public_table("uscg_psc_inspections.parquet")
    f = public_table("deficiencies.parquet")
    c = public_table("operational_controls.parquet")
    counted = f.groupby("record_id").size().reindex(d.record_id, fill_value=0).to_numpy()
    detained = set(c.loc[c.is_detention, "record_id"])
    checks = dict(
        unique_record_id=not d.record_id.duplicated().any(),
        unique_activity_id=not d.psix_activity_id.duplicated().any(),
        deficiency_key_unique=not f.duplicated(["record_id", "deficiency_id"]).any(),
        deficiency_join_complete=set(f.record_id) <= set(d.record_id),
        controls_join_complete=set(c.record_id) <= set(d.record_id),
        deficiency_count_reconciled=bool(np.array_equal(counted, d.deficiency_count.to_numpy())),
        detention_flag_reconciled=bool(np.array_equal(d.record_id.isin(detained), d.detained)),
        foreign_PSC_only=bool(
            d.psc_regime_eligible.all() and d.is_psc_exam.all() and (d.flag != "USA").all()
        ),
        dates_present=bool(d.inspection_date.notna().all()),
        vessel_keys_present=bool(d.vessel_key.notna().all()),
    )
    assert all(checks.values()), checks
    # Labels become eligible history only after all linked event dates plus lag.
    last_issue = f.groupby("record_id").issued_date.max()
    last_control = c.groupby("record_id").date_imposed.max()
    d["event_end"] = pd.concat(
        [
            d.inspection_date.rename("date"),
            d.record_id.map(last_issue).rename("issue"),
            d.record_id.map(last_control).rename("control"),
        ],
        axis=1,
    ).max(axis=1)
    d["inspection_date"] = pd.to_datetime(d.inspection_date).astype("datetime64[ns]")
    d["event_end"] = pd.to_datetime(d.event_end).astype("datetime64[ns]")
    d = d.sort_values(["inspection_date", "record_id"]).reset_index(drop=True)
    pd.DataFrame(
        {
            "column": d.columns,
            "missing": d.isna().sum().to_numpy(),
            "dtype": d.dtypes.astype(str).to_numpy(),
        }
    ).to_csv(OUT / "field_audit.csv", index=False)
    yearly = d.groupby(d.inspection_date.dt.year).agg(
        records=("record_id", "size"),
        vessels=("vessel_key", "nunique"),
        deficiencies=("deficiency_count", "sum"),
        positive=("deficiency_count", lambda x: (x > 0).sum()),
        detentions=("detained", "sum"),
    )
    yearly.to_csv(OUT / "annual_audit.csv")
    result = dict(
        commit=COMMIT,
        records=len(d),
        vessels=d.vessel_key.nunique(),
        deficiency_rows=len(f),
        control_rows=len(c),
        detention_controls=int(c.is_detention.sum()),
        detained_examinations=int(d.detained.sum()),
        checks=checks,
        same_vessel_date_extra=int(d.duplicated(["vessel_key", "inspection_date"]).sum()),
        date_min=str(d.inspection_date.min()),
        date_max=str(d.inspection_date.max()),
        later_issued_deficiencies=int(
            (f.issued_date > f.record_id.map(d.set_index("record_id").inspection_date)).sum()
        ),
        missing_issue_dates=int(f.issued_date.isna().sum()),
        missing_control_imposition_dates=int(c.date_imposed.isna().sum()),
    )
    dump("data_audit.json", result)
    return d


def history_features(d, lag_days=90):
    """For each target, admit records only when max linked event date < t-lag.
    No current-row vessel particulars, prepackaged histories, scope, or outcomes.
    Lagged build year uses the last nonmissing build year on an eligible row.
    """
    features = pd.DataFrame(
        index=d.index,
        columns=[
            "age",
            "past_mean_deficiencies",
            "days_since_previous",
            "past_inspections",
            "past_detentions",
            "history_max_event_ns",
        ],
        dtype=float,
    )
    for _, g in d.groupby("vessel_key", sort=False):
        h = g.sort_values(["event_end", "inspection_date", "record_id"])
        ends = h.event_end.to_numpy(dtype="datetime64[ns]").astype("int64")
        current = g.inspection_date.to_numpy(dtype="datetime64[ns]").astype("int64")
        pos = np.searchsorted(ends, current - lag_days * 86400 * 10**9, side="left")
        counts = h.deficiency_count.to_numpy(float)
        det = h.detained.to_numpy(float)
        sums = np.r_[0, np.cumsum(counts)]
        dsums = np.r_[0, np.cumsum(det)]
        prev_dates = np.maximum.accumulate(
            h.inspection_date.to_numpy(dtype="datetime64[ns]").astype("int64")
        )
        build = pd.to_numeric(h.year_built).astype(float).ffill().to_numpy()
        valid = pos > 0
        ix = np.maximum(0, pos - 1)
        years = g.inspection_date.dt.year.to_numpy(float)
        features.loc[g.index, "age"] = np.where(valid, years - build[ix], np.nan)
        features.loc[g.index, "past_mean_deficiencies"] = np.divide(
            sums[pos], pos, out=np.full(len(pos), np.nan), where=valid
        )
        features.loc[g.index, "days_since_previous"] = np.where(
            valid, (current - prev_dates[ix]) / 86400e9, np.nan
        )
        features.loc[g.index, "past_inspections"] = pos
        features.loc[g.index, "past_detentions"] = dsums[pos]
        features.loc[g.index, "history_max_event_ns"] = np.where(valid, ends[ix].astype(float), np.nan)
    return features


def split_dates(d):
    return np.select(
        [
            d.inspection_date < "2020-01-01",
            d.inspection_date < "2022-01-01",
            d.inspection_date < "2026-01-01",
        ],
        ["train", "validation", "test"],
        default="partial_2026",
    )


def fit_mapping(x):
    return [
        np.sort(x[c].dropna().to_numpy(float))
        for c in ["age", "past_mean_deficiencies", "days_since_previous"]
    ]


def transform_mapping(x, reference):
    u = np.full((len(x), 3), 0.5)
    for j, c in enumerate(["age", "past_mean_deficiencies", "days_since_previous"]):
        raw = x[c].to_numpy(float)
        good = np.isfinite(raw)
        ref = reference[j]
        u[good, j] = (
            np.searchsorted(ref, raw[good], side="left") + np.searchsorted(ref, raw[good], side="right")
        ) / (2 * len(ref))
    # Linear adjacent-term interpolation preserves percentile mean without fake experts.
    z = u * 6
    lo = np.floor(z).astype(int)
    hi = np.minimum(lo + 1, 6)
    frac = z - lo
    p = np.zeros((len(x), 3, 7))
    a, b = np.indices(lo.shape)
    p[a, b, lo] += 1 - frac
    p[a, b, hi] += frac
    return p, u


def rank_metrics(y, score):
    """Group tied scores at a common threshold for ROC and average precision."""
    if np.unique(y).size < 2:
        return dict(roc_auc=np.nan, average_precision=np.nan)
    order = np.argsort(-score)
    idx = np.r_[np.nonzero(np.diff(score[order]))[0], len(y) - 1]
    tp = np.cumsum(y[order])[idx]
    fp = idx + 1 - tp
    recall = tp / tp[-1]
    auc = np.trapezoid(np.r_[0.0, recall], np.r_[0.0, fp / fp[-1]])
    ap = np.dot(np.diff(np.r_[0.0, recall]), tp / (idx + 1))
    return dict(roc_auc=auc, average_precision=ap)


def bootstrap_stream():
    """Restore the initial PCG64 bootstrap state used for the empirical analysis."""
    bitgen = np.random.PCG64(0)
    bitgen.state = {
        "bit_generator": "PCG64",
        "state": {
            "state": 15336836287182933594621067264768659266,
            "inc": 130333317183989306175474614000877736431,
        },
        "has_uint32": 0,
        "uinteger": 0,
    }
    return np.random.Generator(bitgen)


def assessment(d, x, base, quick):
    split = split_dates(d)
    tr = split == "train"
    te = split == "test"
    mapping = fit_mapping(x.loc[tr])
    p, _ = transform_mapping(x, mapping)
    weights = base["criterion_weights"][[0, 4, 5]].copy()
    weights /= weights.sum()
    losses = base["losses"]
    # Endpoint evaluation is batched for speed. Assessment Q uses training-only
    # extrema, so future candidate records cannot change an earlier score.
    scores = np.zeros((len(d), 3))
    for ix in d.groupby(d.inspection_date.dt.year).groups.values():
        q = pl_vikor(p[ix], weights)
        scores[ix] = np.column_stack([q["S"], q["R"], q["Q"]])
    for j in [0, 1]:
        lower = scores[tr, j].min()
        upper = scores[tr, j].max()
        component = (
            np.zeros(len(d))
            if upper == lower
            else np.clip((scores[:, j] - lower) / (upper - lower), 0, 1)
        )
        if j == 0:
            scores[:, 2] = 0.5 * component
        else:
            scores[:, 2] += 0.5 * component
    tw = three_way_decisions(scores[:, 0], losses)
    featurecols = [
        "age",
        "past_mean_deficiencies",
        "days_since_previous",
        "past_inspections",
        "past_detentions",
    ]

    rows = []
    for endpoint in ["deficiency", "detention"]:
        y = (
            (d.deficiency_count.to_numpy() > 0).astype(int)
            if endpoint == "deficiency"
            else d.detained.to_numpy(int)
        )
        for name, sc in [
            ("S", scores[:, 0]),
            ("R", scores[:, 1]),
            ("Q", scores[:, 2]),
            ("Previous burden", np.nan_to_num(x.past_mean_deficiencies.to_numpy(float), nan=0)),
        ]:
            for subset in ["validation", "test"]:
                ix = split == subset
                rows.append(
                    dict(
                        endpoint=endpoint,
                        score=name,
                        split=subset,
                        n=int(ix.sum()),
                        positives=int(y[ix].sum()),
                        **rank_metrics(y[ix], sc[ix]),
                        spearman_def_count=spearmanr(
                            d.loc[ix, "deficiency_count"].to_numpy(float), sc[ix]
                        ).statistic,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "assessment_metrics.csv", index=False)
    result = d[
        [
            "record_id",
            "vessel_key",
            "inspection_date",
            "uscg_originating_unit",
            "deficiency_count",
            "detained",
        ]
    ].copy()
    result["split"] = split
    for j, col in enumerate(["S", "R", "Q"]):
        result[col] = scores[:, j]
    result["nominal_action"] = tw["nominal_action"]
    for col in featurecols:
        result[col] = x[col]
    result.to_parquet(OUT / "assessment_records.parquet", index=False)
    gr = []
    top = []
    for subset in ["validation", "test"]:
        g = result.loc[result.split == subset]
        for act, h in g.groupby("nominal_action"):
            gr.append(
                dict(
                    split=subset,
                    action=act,
                    n=len(h),
                    deficient=int((h.deficiency_count > 0).sum()),
                    deficiencies=int(h.deficiency_count.sum()),
                    detained=int(h.detained.sum()),
                    deficiency_rate=float((h.deficiency_count > 0).mean()),
                    detention_rate=float(h.detained.mean()),
                )
            )
        for name in ["S", "R", "Q"]:
            h = g.sort_values([name, "record_id"], ascending=[False, True]).head(
                int(np.ceil(0.1 * len(g)))
            )
            top.append(
                dict(
                    split=subset,
                    score=name,
                    n_selected=len(h),
                    deficiencies=int(h.deficiency_count.sum()),
                    deficiency_capture=float(h.deficiency_count.sum() / g.deficiency_count.sum()),
                    detained=int(h.detained.sum()),
                    detention_capture=float(h.detained.sum() / g.detained.sum()),
                )
            )
    pd.DataFrame(gr).to_csv(OUT / "action_groups.csv", index=False)
    pd.DataFrame(top).to_csv(OUT / "top_decile.csv", index=False)
    # Resample entire vessels, preserving their serial dependence. Percentile intervals.
    rng = bootstrap_stream()
    g = result.loc[te]
    indices = list(g.groupby("vessel_key", sort=False).indices.values())
    n_boot = 5 if quick else 500
    ci = []
    for endpoint in ["deficiency", "detention"]:
        y = (
            (g.deficiency_count.to_numpy() > 0).astype(int)
            if endpoint == "deficiency"
            else g.detained.to_numpy(int)
        )
        samples = []
        for _ in range(n_boot):
            ix = np.concatenate([indices[k] for k in rng.integers(len(indices), size=len(indices))])
            samples.append([*rank_metrics(y[ix], g.S.to_numpy()[ix]).values()])
        a = np.asarray(samples)
        for j, metric in enumerate(["roc_auc", "average_precision"]):
            ci.append(
                dict(
                    endpoint=endpoint,
                    score="S",
                    metric=metric,
                    lower=np.nanquantile(a[:, j], 0.025),
                    upper=np.nanquantile(a[:, j], 0.975),
                    replications=n_boot,
                    unit="vessel",
                )
            )
    pd.DataFrame(ci).to_csv(OUT / "assessment_ci.csv", index=False)

    dump(
        "assessment_configuration.json",
        dict(weights=weights, losses=losses, lag_days=90, bootstrap=n_boot),
    )
    assert np.all(
        x.loc[x.past_inspections > 0, "history_max_event_ns"].to_numpy()
        < (
            d.loc[x.past_inspections > 0, "inspection_date"].astype("int64").to_numpy()
            - 90 * 86400 * 10**9
        )
    )
    return result, p, weights, losses


def construct_operations(task, profile):
    vessels = (
        task.drop(columns="cohort")
        .reset_index(drop=True)
        .assign(requirement_B="general", mandatory=False)
    )
    specs = {
        "tight": [(0, 16, 7, 10, "general;special"), (2, 16, 6, 9, "general")],
        "staggered": [(0, 12, 7, 10, "general;special"), (4, 16, 7, 10, "general")],
        "expanded": [
            (0, 16, 8, 12, "general;special"),
            (0, 16, 8, 12, "general"),
            (2, 16, 7, 10, "general;special"),
        ],
    }
    inspectors = pd.DataFrame(
        [
            dict(
                inspector_id=f"I{k + 1}",
                availability_start=a,
                availability_end=b,
                regular_work_slots=r,
                max_work_slots=h,
                qualifications=q,
            )
            for k, (a, b, r, h, q) in enumerate(specs[profile])
        ]
    )
    return vessels, inspectors


def sequential_repair(v, i, tw, q, s):
    desired = tw["nominal_action"].copy()
    steps = []
    for step in range(len(v) * 2 + 1):
        res = schedule_milp(
            v,
            i,
            tw["regrets"],
            q,
            supports=s,
            decision_risks=tw["risks"],
            force_actions=dict(zip(v.vessel_id, desired)),
            use_completion_objective=False,
            time_limit=5,
        )
        steps.append(res.solver)
        if res.success:
            final = schedule_milp(
                v,
                i,
                tw["regrets"],
                q,
                supports=s,
                decision_risks=tw["risks"],
                force_actions=dict(zip(v.vessel_id, desired)),
                time_limit=5,
            )
            final.solver["repair_checks"] = steps
            return final
        # Do not interpret a time limit as proof of infeasibility.
        if res.solver["stages"][-1]["status_code"] != 2:
            return res
        choices = []
        for k, a in enumerate(desired):
            ai = int(np.flatnonzero(ACTIONS == a)[0])
            for j in range(ai + 1, 3):
                choices.append(
                    (float(tw["regrets"][k, j] - tw["regrets"][k, ai]), str(v.iloc[k].vessel_id), j, k)
                )
        if not choices:
            return res
        _, _, j, k = min(choices)
        desired[k] = ACTIONS[j]
    raise RuntimeError("Repair did not terminate")


def planning(records, plts, weights, losses, quick):
    tasks = pd.read_csv(DATA / "cohorts.csv", dtype={"vessel_id": str})
    if tasks.groupby("cohort").size().tolist() != [12] * 64:
        raise ValueError("Expected 64 groups of 12 task inputs")
    batches = []
    lookup = records.set_index("record_id", verify_integrity=True).index
    for b, task in tasks.groupby("cohort"):
        pos = lookup.get_indexer(task.vessel_id)
        if np.any(pos < 0):
            raise ValueError("Unknown examination")
        g = records.iloc[pos]
        assert (g.split == "test").all() and g.vessel_key.nunique() == 12
        unit = g.uscg_originating_unit.unique().item()
        period = g.inspection_date.dt.to_period("Q").astype(str).unique().item()
        batches.append((unit, period, g, task))
        if quick:
            break
    rows = []
    sched = []
    attempts = []
    ops = []
    for b, (unit, period, g, task) in enumerate(batches):
        q = pl_vikor(plts[g.index], weights)
        tw = three_way_decisions(q["S"], losses)
        for profile in ["tight", "staggered", "expanded"]:
            v, i = construct_operations(task, profile)
            batch = f"{b:03d}_{profile}"
            ops.append(
                dict(
                    batch=batch,
                    unit=unit,
                    quarter=period,
                    profile=profile,
                    vessels=v.to_dict("records"),
                    inspectors=i.to_dict("records"),
                )
            )
            kw = dict(supports=q["S"], decision_risks=tw["risks"], time_limit=5)
            change = (ACTIONS[None, :] != tw["nominal_action"][:, None]).astype(float)
            results = {}
            results["Integrated"] = schedule_milp(v, i, tw["regrets"], q["Q"], **kw)
            results["Binary"] = schedule_milp(
                v, i, tw["regrets"], q["Q"], allowed_actions=("P", "N"), **kw
            )
            results["Classification repair"] = greedy_schedule(
                v,
                i,
                tw["nominal_action"],
                tw["regrets"],
                q["Q"],
                supports=q["S"],
                decision_risks=tw["risks"],
            )
            results["Regret sequential repair"] = sequential_repair(v, i, tw, q["Q"], q["S"])
            mc = schedule_milp(v, i, change, q["Q"], **kw)
            results["Minimum change"] = mc
            if mc.success:
                k = int(np.sum(mc.schedule.action.to_numpy() != tw["nominal_action"]))
                results["Minimum change then regret"] = schedule_milp(
                    v,
                    i,
                    tw["regrets"],
                    q["Q"],
                    max_action_changes=k,
                    reference_actions=tw["nominal_action"],
                    **kw,
                )
            for method, res in results.items():
                attempts.append(dict(batch=batch, method=method, success=res.success, solver=res.solver))
                if not res.success:
                    continue
                checks = verify_schedule(v, i, res.schedule)
                assert all(checks.values()), checks
                a = res.schedule.action.to_numpy()
                ai = np.array([np.flatnonzero(ACTIONS == t)[0] for t in a])
                comp = res.schedule.completion_slot.fillna(0).to_numpy(float)
                # Evaluate every plan under exactly the same full-reference coefficients.
                row = dict(
                    batch=batch,
                    cohort=b,
                    unit=unit,
                    quarter=period,
                    profile=profile,
                    method=method,
                    tar=float(tw["regrets"][np.arange(len(v)), ai].sum()),
                    ot=float(res.utilization.overtime_slots.sum()),
                    nrwc=float(q["Q"] @ comp / max(q["Q"][a != "N"].sum(), 1e-15)),
                    p_count=int((a == "P").sum()),
                    b_count=int((a == "B").sum()),
                    n_count=int((a == "N").sum()),
                    deficiencies_total=int(g.deficiency_count.sum()),
                    detained_total=int(g.detained.sum()),
                    deficiencies_P=int(g.loc[a == "P", "deficiency_count"].sum()),
                    deficiencies_B=int(g.loc[a == "B", "deficiency_count"].sum()),
                    detained_P=int(g.loc[a == "P", "detained"].sum()),
                    detained_B=int(g.loc[a == "B", "detained"].sum()),
                    checks_pass=True,
                )
                rows.append(row)
                for k, r in res.schedule.iterrows():
                    sched.append(
                        dict(
                            batch=batch,
                            method=method,
                            **r.to_dict(),
                            S=q["S"][k],
                            Q=q["Q"][k],
                            nominal=tw["nominal_action"][k],
                        )
                    )
        if b % 8 == 0:
            print(f"Planning cohorts {b + 1}/{len(batches)}", flush=True)
    dump("planning_instances.json", ops)
    dump("solver_records.json", attempts)
    pd.DataFrame(sched).to_csv(OUT / "planning_schedules.csv", index=False)
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "planning_runs.csv", index=False)
    methods = [
        "Integrated",
        "Binary",
        "Classification repair",
        "Regret sequential repair",
        "Minimum change",
        "Minimum change then regret",
    ]
    common = z.groupby("batch").method.nunique()
    common = common[common == len(methods)].index
    z = z.loc[z.batch.isin(common)]
    if len(common) != len(batches) * 3:
        raise RuntimeError("Incomplete cohort. Inspect solver_records.json before interpreting results.")
    summary = []
    for method, h in z.groupby("method"):
        summary.append(
            dict(
                method=method,
                instances=len(h),
                tar=h.tar.mean(),
                ot=h.ot.mean(),
                nrwc=h.nrwc.mean(),
                p_count=h.p_count.mean(),
                b_count=h.b_count.mean(),
                n_count=h.n_count.mean(),
                deficiency_P=h.deficiencies_P.sum() / max(h.deficiencies_total.sum(), 1),
                deficiency_PB=(h.deficiencies_P + h.deficiencies_B).sum()
                / max(h.deficiencies_total.sum(), 1),
                detention_P=h.detained_P.sum() / max(h.detained_total.sum(), 1),
                detention_PB=(h.detained_P + h.detained_B).sum() / max(h.detained_total.sum(), 1),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "planning_summary.csv", index=False)

    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def run(base, quick):
    from importlib.util import find_spec

    if find_spec("pyarrow") is None:
        raise RuntimeError("Install pyarrow for USCG validation")
    OUT.mkdir(parents=True, exist_ok=True)
    d = audit()
    print("Public input checks passed", len(d), flush=True)
    x = history_features(d)
    records, p, w, losses = assessment(d, x, base, quick)
    planning(records, p, w, losses, quick)
    from overtime import frontier

    frontier(OUT, bootstrap_stream())
