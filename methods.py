"""Assessment, decision losses and capacity-constrained planning."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

ACTIONS = ("P", "B", "N")
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


def validate_plts(
    probabilities: Sequence[float],
    *,
    atol: float = 1e-9,
    max_support: int | None = 3,
) -> np.ndarray:
    """Validate and return one normalized PLTS probability vector.

    The case uses complete PLTSs, so missing probability mass is rejected
    rather than completed silently.
    """

    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("A PLTS must be a one-dimensional vector with at least two terms.")
    if not np.all(np.isfinite(p)):
        raise ValueError("PLTS probabilities must be finite.")
    if np.any(p < -atol):
        raise ValueError("PLTS probabilities cannot be negative.")
    p = np.where(np.abs(p) <= atol, 0.0, p)
    if not np.isclose(p.sum(), 1.0, atol=atol):
        raise ValueError(f"PLTS probabilities must sum to one. The observed sum is {p.sum():.12g}.")
    if max_support is not None and np.count_nonzero(p > atol) > max_support:
        raise ValueError(f"PLTS support exceeds the case limit of {max_support} terms.")
    return p / p.sum()


def plts_score(probabilities: Sequence[float]) -> float:
    p = validate_plts(probabilities, max_support=None)
    semantic = np.linspace(0.0, 1.0, p.size)
    return float(p @ semantic)


def plts_dispersion(probabilities: Sequence[float]) -> float:
    p = validate_plts(probabilities, max_support=None)
    semantic = np.linspace(0.0, 1.0, p.size)
    mean = float(p @ semantic)
    return float(p @ ((semantic - mean) ** 2))


def wasserstein_ordered(a: Sequence[float], b: Sequence[float]) -> float:
    """Normalized first-order Wasserstein distance retained as a baseline."""

    pa = validate_plts(a, max_support=None)
    pb = validate_plts(b, max_support=None)
    if pa.size != pb.size:
        raise ValueError("PLTS vectors must use the same linguistic scale.")
    return float(np.abs(np.cumsum(pa)[:-1] - np.cumsum(pb)[:-1]).sum() / (pa.size - 1))


def wasserstein_ordered2(a: Sequence[float], b: Sequence[float]) -> float:
    """Second-order Wasserstein distance on a normalized ordered term set.

    The exact one-dimensional quantile integral is evaluated on the union of
    the two cumulative-probability partitions.  The result lies in [0, 1].
    """

    pa = validate_plts(a, max_support=None)
    pb = validate_plts(b, max_support=None)
    if pa.size != pb.size:
        raise ValueError("PLTS vectors must use the same linguistic scale.")
    support = np.linspace(0.0, 1.0, pa.size)
    breaks = np.unique(np.r_[0.0, np.cumsum(pa), np.cumsum(pb), 1.0])
    total = 0.0
    ca = np.cumsum(pa)
    cb = np.cumsum(pb)
    for left, right in zip(breaks[:-1], breaks[1:]):
        if right - left <= 1e-15:
            continue
        midpoint = 0.5 * (left + right)
        ia = min(int(np.searchsorted(ca, midpoint, side="right")), pa.size - 1)
        ib = min(int(np.searchsorted(cb, midpoint, side="right")), pb.size - 1)
        total += (right - left) * (support[ia] - support[ib]) ** 2
    return float(np.sqrt(max(total, 0.0)))


def expert_consensus(
    assessments: np.ndarray, *, epsilon: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pairwise-W2 consensus degrees, floored weights, and similarity."""

    x = np.asarray(assessments, dtype=float)
    if x.ndim != 4 or x.shape[0] < 2:
        raise ValueError("Assessments must have shape (experts, vessels, criteria, terms).")
    k_count, m, n, _ = x.shape
    for p in x.reshape(-1, x.shape[-1]):
        validate_plts(p)

    if epsilon <= 0:
        raise ValueError("The consensus weight floor epsilon must be positive.")
    similarity = np.eye(k_count)
    for k in range(k_count):
        for h in range(k + 1, k_count):
            distances = [
                wasserstein_ordered2(x[k, i, j], x[h, i, j]) for i in range(m) for j in range(n)
            ]
            similarity[k, h] = similarity[h, k] = 1.0 - float(np.mean(distances))
    consensus = (similarity.sum(axis=1) - 1.0) / (k_count - 1)
    weights = (consensus + epsilon) / np.sum(consensus + epsilon)
    return consensus, weights, similarity


def local_consensus(assessments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return criterion- and vessel-level mean pairwise similarities."""

    x = np.asarray(assessments, dtype=float)
    if x.ndim != 4 or x.shape[0] < 2:
        raise ValueError("Assessments must have shape (experts, vessels, criteria, terms).")
    k_count, m, n, _ = x.shape
    by_criterion = np.zeros(n)
    by_vessel = np.zeros(m)
    pairs = [(k, h) for k in range(k_count) for h in range(k + 1, k_count)]
    for j in range(n):
        by_criterion[j] = np.mean(
            [
                1.0 - np.mean([wasserstein_ordered2(x[k, i, j], x[h, i, j]) for i in range(m)])
                for k, h in pairs
            ]
        )
    for i in range(m):
        by_vessel[i] = np.mean(
            [
                1.0 - np.mean([wasserstein_ordered2(x[k, i, j], x[h, i, j]) for j in range(n)])
                for k, h in pairs
            ]
        )
    return by_criterion, by_vessel


def aggregate_experts(assessments: np.ndarray, expert_weights: Sequence[float]) -> np.ndarray:
    x = np.asarray(assessments, dtype=float)
    w = np.asarray(expert_weights, dtype=float)
    if x.ndim != 4 or w.shape != (x.shape[0],):
        raise ValueError("Expert weights do not match assessment dimensions.")
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("Expert weights must be nonnegative and sum to one.")
    result = np.tensordot(w, x, axes=(0, 0))
    if not np.allclose(result.sum(axis=-1), 1.0):
        raise RuntimeError("Aggregated PLTS probabilities are not normalized.")
    return result


def expected_ratio(probabilities: Sequence[float], ratio_scale: Sequence[float]) -> float:
    p = validate_plts(probabilities, max_support=None)
    scale = np.asarray(ratio_scale, dtype=float)
    if scale.shape != p.shape or np.any(scale < 1.0):
        raise ValueError("BWM ratio scale must match the PLTS and contain ratios of at least one.")
    return float(p @ scale)


@dataclass(frozen=True)
class BWMResult:
    weights: np.ndarray
    xi: float
    success: bool
    message: str
    variables: int = 0
    constraints: int = 0


def solve_lp(*args, **kwargs):
    """Use the same HiGHS thread count in the weighting and scheduling models."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        return linprog(*args, **kwargs, options={"threads": 1})


def solve_bwm(
    best: int,
    worst: int,
    best_to_others: Sequence[float],
    others_to_worst: Sequence[float],
) -> BWMResult:
    """Solve the linear min-max BWM model stated in the research brief."""

    a_bj = np.asarray(best_to_others, dtype=float)
    a_jw = np.asarray(others_to_worst, dtype=float)
    n = a_bj.size
    if a_jw.shape != (n,) or not (0 <= best < n and 0 <= worst < n):
        raise ValueError("Invalid BWM dimensions or best/worst indices.")
    if best == worst:
        raise ValueError("Best and worst criteria must differ.")
    if np.any(a_bj < 1.0) or np.any(a_jw < 1.0):
        raise ValueError("BWM ratios must be at least one.")

    # Variables are w_1,...,w_n,xi. Each absolute-value constraint is split.
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for j in range(n):
        r = np.zeros(n + 1)
        r[best] += 1.0
        r[j] -= a_bj[j]
        r[-1] = -1.0
        rows.append(r)
        rhs.append(0.0)
        rows.append(-r.copy())
        rows[-1][-1] = -1.0
        rhs.append(0.0)

        r = np.zeros(n + 1)
        r[j] += 1.0
        r[worst] -= a_jw[j]
        r[-1] = -1.0
        rows.append(r)
        rhs.append(0.0)
        rows.append(-r.copy())
        rows[-1][-1] = -1.0
        rhs.append(0.0)

    c = np.zeros(n + 1)
    c[-1] = 1.0
    a_eq = np.zeros((1, n + 1))
    a_eq[0, :n] = 1.0
    result = solve_lp(
        c,
        A_ub=np.vstack(rows),
        b_ub=np.asarray(rhs),
        A_eq=a_eq,
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * (n + 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"BWM optimization failed: {result.message}")
    return BWMResult(result.x[:n], float(result.x[-1]), True, result.message)


def solve_pl_bwm(
    best: int,
    worst: int,
    best_to_others: np.ndarray,
    others_to_worst: np.ndarray,
    ratio_scale: Sequence[float],
) -> BWMResult:
    """Solve probability-weighted absolute-deviation PL-BWM by linearization."""

    abj = np.asarray(best_to_others, dtype=float)
    ajw = np.asarray(others_to_worst, dtype=float)
    ratios = np.asarray(ratio_scale, dtype=float)
    if abj.ndim != 2 or ajw.shape != abj.shape or ratios.shape != (abj.shape[1],):
        raise ValueError("PL-BWM arrays must have shape (criteria, ratio terms).")
    n, l_count = abj.shape
    if not (0 <= best < n and 0 <= worst < n) or best == worst:
        raise ValueError("Invalid PL-BWM best and worst criteria.")
    for p in np.r_[abj, ajw]:
        validate_plts(p, max_support=None)
    if np.any(ratios < 1.0):
        raise ValueError("PL-BWM ratio terms must be at least one.")
    identity = np.zeros_like(ratios)
    identity[0] = 1.0
    if not np.allclose(abj[best], identity) or not np.allclose(ajw[worst], identity):
        raise ValueError("PL-BWM self-comparisons must equal the identity comparison.")
    if not np.allclose(abj[worst], ajw[best]):
        raise ValueError("PL-BWM best-to-worst comparisons must match in both vectors.")

    # Variables: n weights, xi, n*l u deviations, and n*l v deviations.
    xi_idx = n
    u0 = n + 1
    v0 = u0 + n * l_count
    nvar = v0 + n * l_count
    c = np.zeros(nvar)
    c[xi_idx] = 1.0
    rows: list[np.ndarray] = []
    rhs: list[float] = []

    def u_idx(j: int, ell: int) -> int:
        return u0 + j * l_count + ell

    def v_idx(j: int, ell: int) -> int:
        return v0 + j * l_count + ell

    for j in range(n):
        for ell, ratio in enumerate(ratios):
            # u >= |w_B-r*w_j| and v >= |w_j-r*w_W|.
            row = np.zeros(nvar)
            row[best] = 1
            row[j] -= ratio
            row[u_idx(j, ell)] = -1
            rows.append(row)
            rhs.append(0.0)
            row = np.zeros(nvar)
            row[best] = -1
            row[j] += ratio
            row[u_idx(j, ell)] = -1
            rows.append(row)
            rhs.append(0.0)
            row = np.zeros(nvar)
            row[j] = 1
            row[worst] -= ratio
            row[v_idx(j, ell)] = -1
            rows.append(row)
            rhs.append(0.0)
            row = np.zeros(nvar)
            row[j] = -1
            row[worst] += ratio
            row[v_idx(j, ell)] = -1
            rows.append(row)
            rhs.append(0.0)
        row = np.zeros(nvar)
        row[xi_idx] = -1
        for ell in range(l_count):
            row[u_idx(j, ell)] = abj[j, ell]
        rows.append(row)
        rhs.append(0.0)
        row = np.zeros(nvar)
        row[xi_idx] = -1
        for ell in range(l_count):
            row[v_idx(j, ell)] = ajw[j, ell]
        rows.append(row)
        rhs.append(0.0)

    a_eq = np.zeros((1, nvar))
    a_eq[0, :n] = 1.0
    result = solve_lp(
        c,
        A_ub=np.vstack(rows),
        b_ub=np.asarray(rhs),
        A_eq=a_eq,
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * nvar,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"PL-BWM optimization failed: {result.message}")
    return BWMResult(
        result.x[:n],
        float(result.x[xi_idx]),
        True,
        result.message,
        variables=nvar,
        constraints=len(rows) + 1,
    )


def aggregate_criteria_weights(
    individual_weights: np.ndarray, expert_weights: Sequence[float]
) -> np.ndarray:
    individual = np.asarray(individual_weights, dtype=float)
    lam = np.asarray(expert_weights, dtype=float)
    if individual.ndim != 2 or lam.shape != (individual.shape[0],):
        raise ValueError("Individual criterion weights and expert weights are incompatible.")
    result = lam @ individual
    if np.any(result < -1e-10) or not np.isclose(result.sum(), 1.0):
        raise RuntimeError("Aggregated criterion weights are invalid.")
    return result


def pl_vikor(
    group_plts: np.ndarray, criterion_weights: Sequence[float], v: float = 0.5
) -> dict[str, np.ndarray]:
    """Full-distribution W2 PL-VIKOR indices with normalized compromise terms."""

    x = np.asarray(group_plts, dtype=float)
    w = np.asarray(criterion_weights, dtype=float)
    if x.ndim != 3 or w.shape != (x.shape[1],):
        raise ValueError("Group PLTSs must have shape (vessels, criteria, terms).")
    if not 0.0 <= v <= 1.0 or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("VIKOR parameter and criterion weights are invalid.")
    low = np.zeros(x.shape[-1])
    low[0] = 1.0
    high = np.zeros(x.shape[-1])
    high[-1] = 1.0
    risk = np.zeros(x.shape[:2])
    dispersion = np.zeros(x.shape[:2])
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            d_low = wasserstein_ordered2(x[i, j], low)
            d_high = wasserstein_ordered2(x[i, j], high)
            denom = d_low + d_high
            risk[i, j] = 0.5 if np.isclose(denom, 0.0) else d_low / denom
            dispersion[i, j] = plts_dispersion(x[i, j])
    support = risk @ w
    weighted_risk = risk * w[None, :]
    regret = weighted_risk.max(axis=1) / w.max()
    s_range = float(support.max() - support.min())
    r_range = float(regret.max() - regret.min())
    s_norm = np.zeros_like(support) if np.isclose(s_range, 0.0) else (support - support.min()) / s_range
    r_norm = np.zeros_like(regret) if np.isclose(r_range, 0.0) else (regret - regret.min()) / r_range
    priority = v * s_norm + (1.0 - v) * r_norm
    if np.any((support < -1e-10) | (support > 1.0 + 1e-10)):
        raise RuntimeError("Aggregate risk support escaped [0,1].")
    if np.any((regret < -1e-10) | (regret > 1.0 + 1e-10)):
        raise RuntimeError("Maximum criterion risk escaped [0,1].")
    return {
        "criterion_risk": risk,
        "criterion_dispersion": dispersion,
        "S": support,
        "R": regret,
        "Q": priority,
        "S_normalized": s_norm,
        "R_normalized": r_norm,
        "critical_criterion": weighted_risk.argmax(axis=1),
    }


def pl_topsis(group_plts: np.ndarray, criterion_weights: Sequence[float]) -> np.ndarray:
    """Weighted endpoint-distance PL-TOPSIS closeness coefficient."""

    x = np.asarray(group_plts, dtype=float)
    w = np.asarray(criterion_weights, dtype=float)
    low = np.zeros(x.shape[-1])
    low[0] = 1.0
    high = np.zeros(x.shape[-1])
    high[-1] = 1.0
    d_low = np.zeros(x.shape[:2])
    d_high = np.zeros(x.shape[:2])
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            d_low[i, j] = wasserstein_ordered2(x[i, j], low)
            d_high[i, j] = wasserstein_ordered2(x[i, j], high)
    neg = d_low @ w
    pos = d_high @ w
    return neg / np.maximum(neg + pos, 1e-15)


def _unit_interval(values: Sequence[float]) -> np.ndarray:
    """Min--max normalize a finite vector, with a neutral constant fallback."""

    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Values must be a finite one-dimensional vector.")
    spread = float(x.max() - x.min())
    return np.full_like(x, 0.5) if np.isclose(spread, 0.0) else (x - x.min()) / spread


def _validate_group_method_inputs(
    group_plts: np.ndarray, criterion_weights: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(group_plts, dtype=float)
    w = np.asarray(criterion_weights, dtype=float)
    if x.ndim != 3 or w.shape != (x.shape[1],):
        raise ValueError("Group PLTSs must have shape (alternatives, criteria, terms).")
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("Criterion weights must be nonnegative and sum to one.")
    for p in x.reshape(-1, x.shape[-1]):
        validate_plts(p, max_support=None)
    return x, w


def gao_interval_topsis_twd(
    individual_plts: np.ndarray,
    criterion_weights: Sequence[float],
    *,
    sigma: float = 0.25,
) -> dict[str, np.ndarray]:
    """Gao's interval 2-tuple TOPSIS--TWD operator (Eqs. 15--25).

    Gao's source data contain one 2-tuple per expert.  For a common-input
    benchmark, each expert PLTS is therefore represented by its expected
    normalized linguistic index before the paper's expert-wise minimum and
    maximum bounds are formed.  All subsequent distance, closeness, loss and
    vessel-specific threshold equations follow the published formulation.
    """

    x = np.asarray(individual_plts, dtype=float)
    w = np.asarray(criterion_weights, dtype=float)
    if x.ndim != 4 or w.shape != (x.shape[2],):
        raise ValueError("Individual PLTSs must have shape (experts, alternatives, criteria, terms).")
    if not 0.0 <= sigma < 0.5:
        raise ValueError("Gao's risk-avoidance coefficient must lie in [0, 0.5).")
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("Criterion weights must be nonnegative and sum to one.")
    for p in x.reshape(-1, x.shape[-1]):
        validate_plts(p, max_support=None)

    semantic = np.linspace(0.0, 1.0, x.shape[-1])
    expert_values = np.tensordot(x, semantic, axes=([-1], [0]))
    lower = expert_values.min(axis=0)
    upper = expert_values.max(axis=0)
    positive = np.stack([lower.max(axis=0), upper.max(axis=0)], axis=-1)
    negative = np.stack([lower.min(axis=0), upper.min(axis=0)], axis=-1)
    intervals = np.stack([lower, upper], axis=-1)
    d_pos_criterion = np.sqrt(0.5 * np.sum((intervals - positive[None, :, :]) ** 2, axis=-1))
    d_neg_criterion = np.sqrt(0.5 * np.sum((intervals - negative[None, :, :]) ** 2, axis=-1))
    d_pos = d_pos_criterion @ w
    d_neg = d_neg_criterion @ w
    support = d_neg / np.maximum(d_pos + d_neg, 1e-15)

    # Eqs. (21)--(25): correct-decision losses are zero and the boundary
    # losses are sigma-scaled versions of the two error distances.
    lambda_pn = d_neg
    lambda_np = d_pos
    lambda_bp = sigma * d_pos
    lambda_bn = sigma * d_neg
    alpha = (lambda_pn - lambda_bn) / np.maximum((lambda_pn - lambda_bn) + lambda_bp, 1e-15)
    beta = lambda_bn / np.maximum(lambda_bn + (lambda_np - lambda_bp), 1e-15)
    native_action = np.where(support >= alpha, "P", np.where(support <= beta, "N", "B"))
    return {
        "S": support,
        "R": support.copy(),
        "Q": support.copy(),
        "native_action": native_action.astype(object),
        "alpha_native": alpha,
        "beta_native": beta,
        "interval_lower": lower,
        "interval_upper": upper,
        "sigma": np.array(sigma),
    }


def chen_yin_three_way_todim(
    group_plts: np.ndarray,
    criterion_weights: Sequence[float],
    *,
    theta: float = 1.0,
) -> dict[str, np.ndarray]:
    """Three-way TODIM assessment adapted from Chen and Yin (Eqs. 18--26).

    Probability adjustment in their Definition 5 is the common-mass
    refinement of two PLTSs. With exponent two, Eq. (7) is the ordered W2
    distance already implemented above.  The paper's PID--MD and MD--NID
    strata are retained.  A monotone [0,1] encoding preserves their rule that
    every upper-stratum alternative outranks every lower-stratum alternative.
    """

    x, w = _validate_group_method_inputs(group_plts, criterion_weights)
    if theta <= 0:
        raise ValueError("The TODIM loss-attitude parameter must be positive.")
    score = np.apply_along_axis(plts_score, -1, x)
    relative = w / max(float(w.max()), 1e-15)
    relative_sum = float(relative.sum())

    def criterion_dominance(pa: np.ndarray, pb: np.ndarray, j: int) -> float:
        sa, sb = plts_score(pa), plts_score(pb)
        distance = wasserstein_ordered2(pa, pb)
        if np.isclose(sa, sb):
            return 0.0
        if sa > sb:
            return float(np.sqrt(relative[j] * distance / relative_sum))
        return float(-np.sqrt(relative_sum * distance / max(relative[j], 1e-15)) / theta)

    m, n = x.shape[:2]
    dominance = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if a != b:
                dominance[a, b] = sum(criterion_dominance(x[a, j], x[b, j], j) for j in range(n))
    overall = dominance.sum(axis=1)

    median_plts = x.mean(axis=0)
    median_dominance = 0.0
    for b in range(m):
        median_dominance += sum(criterion_dominance(median_plts[j], x[b, j], j) for j in range(n))
    pid, nid, md = float(overall.max()), float(overall.min()), float(median_dominance)
    upper = np.sum(score >= np.apply_along_axis(plts_score, -1, median_plts)[None, :], axis=1) > n / 2
    upper_value = np.clip((overall - md) / max(pid - md, 1e-15), 0.0, 1.0)
    lower_value = np.clip((overall - nid) / max(md - nid, 1e-15), 0.0, 1.0)
    priority = np.where(upper, 0.5 + 0.5 * upper_value, 0.5 * lower_value)
    return {
        "S": priority,
        "R": priority.copy(),
        "Q": priority.copy(),
        "native_action": np.where(upper, "PID--MD", "MD--NID").astype(object),
        "overall_dominance": overall,
        "PID": np.array(pid),
        "MD": np.array(md),
        "NID": np.array(nid),
        "theta": np.array(theta),
    }


def plts_js_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Cairang et al.'s square-root Jensen--Shannon PLTS distance (Eqs. 13--14)."""

    pa = validate_plts(a, max_support=None)
    pb = validate_plts(b, max_support=None)
    if pa.shape != pb.shape:
        raise ValueError("PLTS vectors must use the same linguistic scale.")
    semantic = np.linspace(0.0, 1.0, pa.size)
    ma = semantic * pa
    mb = semantic * pb
    # A degenerate lowest-term PLTS makes the paper's transformed sum zero;
    # retaining the original mass is the continuous limiting fallback.
    ma = pa.copy() if np.isclose(ma.sum(), 0.0) else ma / ma.sum()
    mb = pb.copy() if np.isclose(mb.sum(), 0.0) else mb / mb.sum()
    midpoint = 0.5 * (ma + mb)

    def kl(p: np.ndarray, q: np.ndarray) -> float:
        mask = p > 0
        return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))

    return float(np.sqrt(max(0.5 * kl(ma, midpoint) + 0.5 * kl(mb, midpoint), 0.0)))


def _state_similarity_probability(
    group_plts: np.ndarray,
    weights: np.ndarray,
    state_mask: np.ndarray,
    threshold: float,
    distance,
) -> np.ndarray:
    """Weighted similarity-class conditional probabilities used by PL-TWD methods."""

    m, n = group_plts.shape[:2]
    probability = np.zeros(m)
    for i in range(m):
        for j in range(n):
            similarity = np.array([1.0 - distance(group_plts[i, j], group_plts[k, j]) for k in range(m)])
            members = similarity >= threshold - 1e-12
            probability[i] += weights[j] * float(np.mean(state_mask[members]))
    return np.clip(probability, 0.0, 1.0)


def _region_priority(native_action: np.ndarray, chosen_utility: np.ndarray) -> np.ndarray:
    """Encode the published POS > BND > NEG ranking rule on [0,1]."""

    utility = _unit_interval(chosen_utility)
    base = np.array([2.0 if a == "P" else 1.0 if a == "B" else 0.0 for a in native_action])
    return (base + utility) / 3.0


def wang_pl_pt_twd(
    group_plts: np.ndarray,
    criterion_weights: Sequence[float],
    state_mask: Sequence[bool],
    *,
    similarity_threshold: float = 0.75,
    gain_curvature: float = 0.88,
    loss_curvature: float = 0.88,
    loss_aversion: float = 2.25,
    gain_probability: float = 0.61,
    loss_probability: float = 0.69,
    utility_pursuit: float = 0.75,
) -> dict[str, np.ndarray]:
    """PL-prospect-TWD operator following Wang, Zhan and Zhang (Eqs. 3.11--3.27).

    The paper's state-labelled similarity classes, satisfaction, prospect
    value, probability-weighting and relative-utility equations are retained.
    W2 is used only as the common full-grid PLTS compatibility distance because
    the source's bespoke distance is defined for sparse term lists rather than
    the fixed seven-position vectors used by this benchmark.
    """

    x, w = _validate_group_method_inputs(group_plts, criterion_weights)
    state = np.asarray(state_mask, dtype=bool)
    if state.shape != (x.shape[0],):
        raise ValueError("State labels must match the number of alternatives.")
    if not 0.5 <= similarity_threshold <= 1.0 or not 0.5 < utility_pursuit <= 1.0:
        raise ValueError("Invalid Wang PL-PT-TWD threshold or utility-pursuit coefficient.")

    terms = np.arange(x.shape[-1], dtype=float)
    score_index = np.tensordot(x, terms, axes=([-1], [0]))
    deviation = np.sqrt(np.sum((x * (terms[None, None, :] - score_index[..., None])) ** 2, axis=-1))
    entropy = -np.sum(np.where(x > 0, x * np.log2(np.maximum(x, 1e-300)), 0.0), axis=-1) / np.log2(
        x.shape[-1]
    )
    satisfaction = 1.0 - np.exp(-score_index / np.sqrt(deviation**2 + entropy**2 + (x.shape[-1] - 1)))

    gains = satisfaction - satisfaction.min(axis=0, keepdims=True)
    losses = satisfaction - satisfaction.max(axis=0, keepdims=True)
    value_gain = gains**gain_curvature
    value_loss = -loss_aversion * (-losses) ** loss_curvature
    eta = np.broadcast_to(w[None, :], gains.shape)

    def probability_weight(prob: np.ndarray, power: float) -> np.ndarray:
        numerator = prob**power
        return numerator / np.maximum((numerator + (1.0 - prob) ** power) ** (1.0 / power), 1e-15)

    prospect = np.sum(probability_weight(eta, gain_probability) * value_gain, axis=1)
    prospect += np.sum(probability_weight(eta, loss_probability) * value_loss, axis=1)
    prospect /= max(float(np.max(np.abs(prospect))), 1e-15)
    support = _state_similarity_probability(x, w, state, similarity_threshold, wasserstein_ordered2)
    pmin, pmax = float(prospect.min()), float(prospect.max())
    utilities = np.column_stack(
        [
            (prospect - pmin) * support,
            utility_pursuit * (prospect - pmin) * support
            + utility_pursuit * (pmax - prospect) * (1.0 - support),
            (pmax - prospect) * (1.0 - support),
        ]
    )
    native_idx = np.argmax(utilities, axis=1)
    native_action = np.asarray(ACTIONS, dtype=object)[native_idx]
    priority = _region_priority(native_action, utilities[np.arange(len(native_idx)), native_idx])
    return {
        "S": support,
        "R": prospect,
        "Q": priority,
        "native_action": native_action,
        "utilities": utilities,
        "prospect": prospect,
        "similarity_threshold": np.array(similarity_threshold),
        "utility_pursuit": np.array(utility_pursuit),
    }


def cairang_js_rt_moora_twd(
    group_plts: np.ndarray,
    state_mask: Sequence[bool],
    *,
    similarity_threshold: float = 0.35,
    risk_aversion: float = 0.88,
    regret_aversion: float = 0.30,
    utility_pursuit: float = 0.80,
) -> dict[str, np.ndarray]:
    """JS--regret-theory--MOORA PL-TWD operator (Eqs. 14--27)."""

    x = np.asarray(group_plts, dtype=float)
    if x.ndim != 3:
        raise ValueError("Group PLTSs must have shape (alternatives, criteria, terms).")
    for p in x.reshape(-1, x.shape[-1]):
        validate_plts(p, max_support=None)
    state = np.asarray(state_mask, dtype=bool)
    if state.shape != (x.shape[0],):
        raise ValueError("State labels must match the number of alternatives.")
    if not 0.0 <= similarity_threshold <= 0.5 or not 0.5 < utility_pursuit <= 1.0:
        raise ValueError("Invalid Cairang et al. threshold or utility-pursuit coefficient.")

    m, n = x.shape[:2]
    spread = np.zeros(n)
    for j in range(n):
        spread[j] = sum(plts_js_distance(x[i, j], x[k, j]) for i in range(m) for k in range(m))
    weights = spread / spread.sum() if spread.sum() > 1e-15 else np.full(n, 1.0 / n)
    support = _state_similarity_probability(x, weights, state, similarity_threshold, plts_js_distance)

    score = np.apply_along_axis(plts_score, -1, x)
    utility = score**risk_aversion
    omega = np.zeros_like(utility)
    for i in range(m):
        for j in range(n):
            delta = utility[i, j] - utility[:, j]
            omega[i, j] = np.sum(1.0 - np.exp(-regret_aversion * delta))
    denom = np.sqrt(np.sum(omega**2, axis=0))
    normalized = np.divide(omega, denom[None, :], out=np.zeros_like(omega), where=denom[None, :] > 1e-15)
    comprehensive = normalized @ weights
    omin, omax = float(comprehensive.min()), float(comprehensive.max())
    utilities = np.column_stack(
        [
            (comprehensive - omin) * support,
            utility_pursuit * (comprehensive - omin) * support
            + utility_pursuit * (omax - comprehensive) * (1.0 - support),
            (omax - comprehensive) * (1.0 - support),
        ]
    )
    native_idx = np.argmax(utilities, axis=1)
    native_action = np.asarray(ACTIONS, dtype=object)[native_idx]
    priority = _region_priority(native_action, utilities[np.arange(m), native_idx])
    return {
        "S": support,
        "R": comprehensive,
        "Q": priority,
        "native_action": native_action,
        "utilities": utilities,
        "attribute_weights": weights,
        "similarity_threshold": np.array(similarity_threshold),
        "utility_pursuit": np.array(utility_pursuit),
    }


def validate_loss_order(losses: Mapping[str, float]) -> None:
    required = {"PP", "PN", "BP", "BN", "NP", "NN"}
    if set(losses) != required:
        raise ValueError(f"Loss mapping must contain {sorted(required)}.")
    if min(losses.values()) < 0:
        raise ValueError("Losses must be nonnegative.")
    if not (losses["PP"] <= losses["BP"] < losses["NP"]):
        raise ValueError("Loss order for state D is invalid.")
    if not (losses["NN"] <= losses["BN"] < losses["PN"]):
        raise ValueError("Loss order for state not-D is invalid.")


def three_way_decisions(support: Sequence[float], losses: Mapping[str, float]) -> dict[str, np.ndarray]:
    validate_loss_order(losses)
    s = np.asarray(support, dtype=float)
    if np.any((s < 0) | (s > 1)):
        raise ValueError("Risk support degrees must be in [0,1].")
    risk = np.column_stack(
        [
            losses["PP"] * s + losses["PN"] * (1.0 - s),
            losses["BP"] * s + losses["BN"] * (1.0 - s),
            losses["NP"] * s + losses["NN"] * (1.0 - s),
        ]
    )
    nominal_idx = np.argmin(risk, axis=1)
    regrets = risk - risk.min(axis=1, keepdims=True)
    alpha = (losses["PN"] - losses["BN"]) / (losses["PN"] - losses["BN"] + losses["BP"] - losses["PP"])
    beta = (losses["BN"] - losses["NN"]) / (losses["BN"] - losses["NN"] + losses["NP"] - losses["BP"])
    if not 0.0 <= beta <= alpha <= 1.0:
        raise ValueError(f"Threshold ordering is invalid: beta={beta}, alpha={alpha}.")
    # Conservative tie rule: P wins the P/B tie at alpha; B wins the B/N tie at beta.
    threshold_idx = np.where(s >= alpha, 0, np.where(s < beta, 2, 1))
    if not np.array_equal(nominal_idx, threshold_idx):
        raise RuntimeError("Threshold and minimum-risk decisions disagree.")
    return {
        "risks": risk,
        "regrets": regrets,
        "nominal_index": nominal_idx,
        "nominal_action": np.asarray(ACTIONS, dtype=object)[nominal_idx],
        "alpha": np.array(alpha),
        "beta": np.array(beta),
    }


def _qualified(requirement: str, qualifications: str) -> bool:
    allowed = {q.strip() for q in str(qualifications).split(";") if q.strip()}
    return requirement in allowed or "all" in allowed


@dataclass
class ScheduleResult:
    success: bool
    schedule: pd.DataFrame
    utilization: pd.DataFrame
    metrics: dict[str, float]
    solver: dict[str, object]


def schedule_milp(
    vessels: pd.DataFrame,
    inspectors: pd.DataFrame,
    action_regrets: np.ndarray,
    priorities: Sequence[float],
    *,
    supports: Sequence[float] | None = None,
    decision_risks: np.ndarray | None = None,
    allowed_actions: Sequence[str] = ACTIONS,
    force_actions: Mapping[str, str] | None = None,
    use_completion_objective: bool = True,
    time_limit: float = 20.0,
    regret_tolerance: float = 0.0,
    max_action_changes: int | None = None,
    reference_actions: Sequence[str] | None = None,
    max_total_overtime: float | None = None,
    presolve: bool = True,
    indexed: bool = True,
    mip_tolerance: float = 1e-6,
) -> ScheduleResult:
    """Solve action selection and discrete-time scheduling lexicographically."""

    allowed = set(allowed_actions)
    if not allowed <= set(ACTIONS) or "N" not in allowed:
        raise ValueError("Allowed actions must be a subset of P/B/N and include N.")
    regrets = np.asarray(action_regrets, dtype=float)
    qvals = np.asarray(priorities, dtype=float)
    svals = qvals if supports is None else np.asarray(supports, dtype=float)
    m = len(vessels)
    q = len(inspectors)
    if regrets.shape != (m, 3) or qvals.shape != (m,) or svals.shape != (m,):
        raise ValueError("Scheduling values do not match the vessel count.")
    if regret_tolerance < 0:
        raise ValueError("Regret tolerance must be nonnegative.")
    if max_total_overtime is not None and (
        not np.isfinite(max_total_overtime) or max_total_overtime < 0
    ):
        raise ValueError("Total overtime limit must be finite and nonnegative.")
    risks = regrets if decision_risks is None else np.asarray(decision_risks, dtype=float)
    if risks.shape != (m, 3):
        raise ValueError("Decision risks do not match the vessel count.")
    force_actions = dict(force_actions or {})

    # Variable registry.
    names: list[tuple[object, ...]] = []
    x_index: dict[tuple[int, str], int] = {}
    y_index: dict[tuple[int, int, int, str], int] = {}
    o_index: dict[int, int] = {}
    c_index: dict[int, int] = {}
    lower: list[float] = []
    upper: list[float] = []
    integrality: list[int] = []

    def add_var(name: tuple[object, ...], lb: float, ub: float, integer: int) -> int:
        idx = len(names)
        names.append(name)
        lower.append(lb)
        upper.append(ub)
        integrality.append(integer)
        return idx

    for i in range(m):
        for action in ACTIONS:
            ub = 1.0 if action in allowed else 0.0
            x_index[i, action] = add_var(("x", i, action), 0.0, ub, 1)

    horizon = int(max(vessels["latest_slot"].max(), inspectors["availability_end"].max()))
    for i, vessel in vessels.reset_index(drop=True).iterrows():
        for action in ("P", "B"):
            if action not in allowed:
                continue
            duration = int(vessel[f"duration_{action}"])
            requirement = str(vessel[f"requirement_{action}"])
            for k, inspector in inspectors.reset_index(drop=True).iterrows():
                if not _qualified(requirement, inspector["qualifications"]):
                    continue
                first = max(int(vessel["earliest_slot"]), int(inspector["availability_start"]))
                last = min(int(vessel["latest_slot"]), int(inspector["availability_end"])) - duration
                for start in range(first, last + 1):
                    y_index[i, k, start, action] = add_var(("y", i, k, start, action), 0.0, 1.0, 1)

    for i in range(m):
        c_index[i] = add_var(("C", i), 0.0, float(horizon), 0)

    for k in range(q):
        max_overtime = max(
            0, int(inspectors.iloc[k]["max_work_slots"] - inspectors.iloc[k]["regular_work_slots"])
        )
        o_index[k] = add_var(("o", k), 0.0, float(max_overtime), 0)

    if indexed:
        # Index each feasible assignment once. The original builder rescanned the
        # full assignment dictionary for every linking, occupancy, and work row.
        by_ia: dict[tuple[int, str], list[int]] = {}
        by_i: dict[int, list[tuple[int, int]]] = {}
        by_k: dict[int, list[tuple[int, int]]] = {}
        by_kslot: dict[tuple[int, int], list[int]] = {}
        for (i, k, start, action), idx in y_index.items():
            duration = int(vessels.iloc[i][f"duration_{action}"])
            by_ia.setdefault((i, action), []).append(idx)
            by_i.setdefault(i, []).append((idx, start + duration))
            by_k.setdefault(k, []).append((idx, duration))
            for slot in range(start, start + duration):
                by_kslot.setdefault((k, slot), []).append(idx)

    nvar = len(names)
    row_i: list[int] = []
    col_i: list[int] = []
    values: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add_constraint(coefficients: Mapping[int, float], lb: float, ub: float) -> None:
        row = len(lbs)
        for col, value in coefficients.items():
            if value != 0.0:
                row_i.append(row)
                col_i.append(col)
                values.append(float(value))
        lbs.append(float(lb))
        ubs.append(float(ub))

    if indexed:
        for i in range(m):
            add_constraint({x_index[i, a]: 1.0 for a in ACTIONS}, 1.0, 1.0)
            for action in ("P", "B"):
                coeff = {x_index[i, action]: -1.0}
                for idx in by_ia.get((i, action), ()):
                    coeff[idx] = 1.0
                add_constraint(coeff, 0.0, 0.0)

            completion_coeff: dict[int, float] = {c_index[i]: 1.0}
            for idx, completion_slot in by_i.get(i, ()):
                completion_coeff[idx] = -completion_slot
            add_constraint(completion_coeff, 0.0, 0.0)

        for k in range(q):
            for slot in range(horizon):
                coeff: dict[int, float] = {idx: 1.0 for idx in by_kslot.get((k, slot), ())}
                if coeff:
                    add_constraint(coeff, -np.inf, 1.0)

            work_coeff: dict[int, float] = {o_index[k]: -1.0}
            hard_coeff: dict[int, float] = {}
            for idx, duration in by_k.get(k, ()):
                work_coeff[idx] = float(duration)
                hard_coeff[idx] = float(duration)
            add_constraint(work_coeff, -np.inf, float(inspectors.iloc[k]["regular_work_slots"]))
            add_constraint(hard_coeff, -np.inf, float(inspectors.iloc[k]["max_work_slots"]))

    else:
        for i in range(m):
            add_constraint({x_index[i, a]: 1.0 for a in ACTIONS}, 1.0, 1.0)
            for action in ("P", "B"):
                coeff = {x_index[i, action]: -1.0}
                for key, idx in y_index.items():
                    ii, _, _, aa = key
                    if ii == i and aa == action:
                        coeff[idx] = 1.0
                add_constraint(coeff, 0.0, 0.0)

            completion_coeff: dict[int, float] = {c_index[i]: 1.0}
            for (ii, _k, start, action), idx in y_index.items():
                if ii == i:
                    completion_coeff[idx] = -(start + int(vessels.iloc[i][f"duration_{action}"]))
            add_constraint(completion_coeff, 0.0, 0.0)

        for k in range(q):
            for slot in range(horizon):
                coeff: dict[int, float] = {}
                for (i, kk, start, action), idx in y_index.items():
                    duration = int(vessels.iloc[i][f"duration_{action}"])
                    if kk == k and start <= slot < start + duration:
                        coeff[idx] = 1.0
                if coeff:
                    add_constraint(coeff, -np.inf, 1.0)

            work_coeff: dict[int, float] = {o_index[k]: -1.0}
            hard_coeff: dict[int, float] = {}
            for (i, kk, _, action), idx in y_index.items():
                if kk == k:
                    duration = float(vessels.iloc[i][f"duration_{action}"])
                    work_coeff[idx] = duration
                    hard_coeff[idx] = duration
            add_constraint(work_coeff, -np.inf, float(inspectors.iloc[k]["regular_work_slots"]))
            add_constraint(hard_coeff, -np.inf, float(inspectors.iloc[k]["max_work_slots"]))

    # Mandatory and other externally fixed actions.
    for i, vessel in vessels.reset_index(drop=True).iterrows():
        if bool(vessel.get("mandatory", False)):
            add_constraint({x_index[i, "P"]: 1.0}, 1.0, 1.0)
        vessel_id = str(vessel["vessel_id"])
        if vessel_id in force_actions:
            action = force_actions[vessel_id]
            add_constraint({x_index[i, action]: 1.0}, 1.0, 1.0)

    matrix = coo_matrix((values, (row_i, col_i)), shape=(len(lbs), nvar)).tocsr()
    base_lb = np.asarray(lbs)
    base_ub = np.asarray(ubs)

    if max_total_overtime is not None:
        overtime_row = np.zeros(nvar)
        for idx in o_index.values():
            overtime_row[idx] = 1.0
        matrix = vstack([matrix, coo_matrix(overtime_row.reshape(1, -1))]).tocsr()
        base_lb = np.append(base_lb, -np.inf)
        base_ub = np.append(base_ub, float(max_total_overtime))

    c1 = np.zeros(nvar)
    if max_action_changes is not None:
        if reference_actions is None or len(reference_actions) != m:
            raise ValueError("Reference actions are required for a change limit.")
        change_coeff = {
            x_index[i, a]: 1.0 for i in range(m) for a in ACTIONS if a != reference_actions[i]
        }
        change_row = np.zeros(nvar)
        for idx, value in change_coeff.items():
            change_row[idx] = value
        matrix = vstack([matrix, coo_matrix(change_row.reshape(1, -1))]).tocsr()
        base_lb = np.append(base_lb, -np.inf)
        base_ub = np.append(base_ub, float(max_action_changes))
    for i in range(m):
        for action in ACTIONS:
            c1[x_index[i, action]] = regrets[i, ACTION_INDEX[action]]
    c2 = np.zeros(nvar)
    for idx in o_index.values():
        c2[idx] = 1.0
    c3 = np.zeros(nvar)
    for i, idx in c_index.items():
        c3[idx] = qvals[i]

    options = {"time_limit": float(time_limit), "mip_rel_gap": 0.0, "presolve": bool(presolve)}
    options.update(
        threads=1,
        mip_feasibility_tolerance=mip_tolerance,
        primal_feasibility_tolerance=1e-7,
        dual_feasibility_tolerance=1e-7,
        mip_abs_gap=0.0,
    )
    solve_records: list[dict[str, object]] = []

    def solve_stage(c: np.ndarray, a_mat, lb_vec, ub_vec, stage: str):
        t0 = perf_counter()
        integers = np.asarray(integrality)
        bounds = Bounds(np.asarray(lower), np.asarray(upper))
        cons = LinearConstraint(a_mat, lb_vec, ub_vec)
        with warnings.catch_warnings():
            # SciPy forwards these HiGHS controls to the backend.
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*", category=RuntimeWarning
            )
            start = perf_counter()
            res = milp(c, integrality=integers, bounds=bounds, constraints=cons, options=options)
            elapsed = perf_counter() - start
        if res.x is not None:
            x = res.x
            ax = cons.A @ x
            whole = x[integers == 1]
            err = max(
                0.0,
                np.max(cons.lb - ax),
                np.max(ax - cons.ub),
                np.max(bounds.lb - x),
                np.max(x - bounds.ub),
                np.max(abs(whole - np.rint(whole))),
                abs(c @ x - res.fun),
            )
            if err > 1.1e-6:
                raise RuntimeError(f"Invalid incumbent at {stage}, residual {err}")
        stage_elapsed = perf_counter() - t0
        solve_records.append(
            {
                "stage": stage,
                "status_code": int(res.status),
                "message": str(res.message),
                "objective": None if res.fun is None else float(res.fun),
                "mip_gap": None if getattr(res, "mip_gap", None) is None else float(res.mip_gap),
                "mip_nodes": None
                if getattr(res, "mip_node_count", None) is None
                else int(res.mip_node_count),
                "runtime_seconds": elapsed,
                "stage_seconds": stage_elapsed,
                "lower_bound": getattr(res, "mip_dual_bound", None),
                "max_violation": float(err) if res.x is not None else None,
            }
        )
        return res

    def failed_solver_metadata() -> dict[str, object]:
        return {
            "solver": "SciPy scipy.optimize.milp (HiGHS)",
            "success": False,
            "stages": solve_records,
            "variables": nvar,
            "binary_variables": int(np.sum(np.asarray(integrality) == 1)),
            "constraints": int(matrix.shape[0]),
            "total_runtime_seconds": float(sum(float(r["runtime_seconds"]) for r in solve_records)),
            "final_mip_gap": solve_records[-1]["mip_gap"] if solve_records else None,
            "regret_tolerance": regret_tolerance,
        }

    res1 = solve_stage(c1, matrix, base_lb, base_ub, "regret")
    if not res1.success:
        return ScheduleResult(False, pd.DataFrame(), pd.DataFrame(), {}, failed_solver_metadata())
    tol1 = max(1e-8, 1e-7 * max(1.0, abs(float(res1.fun)))) + regret_tolerance * max(
        abs(float(res1.fun)), 1e-8
    )
    matrix2 = vstack([matrix, coo_matrix(c1.reshape(1, -1))]).tocsr()
    lb2 = np.append(base_lb, -np.inf)
    ub2 = np.append(base_ub, float(res1.fun) + tol1)
    res2 = solve_stage(c2, matrix2, lb2, ub2, "overtime")
    if not res2.success:
        return ScheduleResult(False, pd.DataFrame(), pd.DataFrame(), {}, failed_solver_metadata())

    chosen = res2
    if use_completion_objective:
        tol2 = max(1e-8, 1e-7 * max(1.0, abs(float(res2.fun))))
        matrix3 = vstack([matrix2, coo_matrix(c2.reshape(1, -1))]).tocsr()
        lb3 = np.append(lb2, -np.inf)
        ub3 = np.append(ub2, float(res2.fun) + tol2)
        res3 = solve_stage(c3, matrix3, lb3, ub3, "risk_weighted_completion")
        if not res3.success:
            return ScheduleResult(False, pd.DataFrame(), pd.DataFrame(), {}, failed_solver_metadata())
        chosen = res3

    z = chosen.x
    rows = []
    for i, vessel in vessels.reset_index(drop=True).iterrows():
        action = max(ACTIONS, key=lambda a: z[x_index[i, a]])
        row = {
            "vessel_id": vessel["vessel_id"],
            "action": action,
            "inspector": "",
            "start_slot": np.nan,
            "completion_slot": np.nan,
            "duration_slots": 0,
            "mandatory": bool(vessel.get("mandatory", False)),
        }
        if action in ("P", "B"):
            selected = [
                (k, start, idx)
                for (ii, k, start, aa), idx in y_index.items()
                if ii == i and aa == action and z[idx] > 0.5
            ]
            if len(selected) != 1:
                raise RuntimeError(f"Expected one assignment for vessel {i}, action {action}.")
            k, start, _ = selected[0]
            duration = int(vessel[f"duration_{action}"])
            row.update(
                {
                    "inspector": inspectors.iloc[k]["inspector_id"],
                    "start_slot": int(start),
                    "completion_slot": int(start + duration),
                    "duration_slots": duration,
                }
            )
            if not np.isclose(z[c_index[i]], start + duration, atol=1e-6):
                raise RuntimeError(f"Completion-time variable is inconsistent for vessel {i}.")
        rows.append(row)
    schedule = pd.DataFrame(rows)

    util_rows = []
    for k, inspector in inspectors.reset_index(drop=True).iterrows():
        assigned = schedule[schedule["inspector"] == inspector["inspector_id"]]
        used = int(assigned["duration_slots"].sum())
        overtime = max(0, used - int(inspector["regular_work_slots"]))
        util_rows.append(
            {
                "inspector_id": inspector["inspector_id"],
                "assigned_tasks": int(len(assigned)),
                "used_slots": used,
                "regular_work_slots": int(inspector["regular_work_slots"]),
                "max_work_slots": int(inspector["max_work_slots"]),
                "overtime_slots": overtime,
                "utilization": used / float(inspector["max_work_slots"]),
            }
        )
    utilization = pd.DataFrame(util_rows)
    actions = schedule["action"].map(ACTION_INDEX).to_numpy()
    completion = schedule["completion_slot"].fillna(0.0).to_numpy(float)
    nominal = regrets.argmin(axis=1)
    metrics = {
        "total_regret": float(regrets[np.arange(m), actions].sum()),
        "total_overtime_slots": float(utilization["overtime_slots"].sum()),
        "total_decision_risk": float(risks[np.arange(m), actions].sum()),
        "risk_weighted_completion": float(qvals @ completion),
        "normalized_risk_weighted_completion": float(
            qvals @ completion / max(qvals[schedule["action"].to_numpy() != "N"].sum(), 1e-15)
        ),
        "missed_risk_exposure": float(svals[schedule["action"].to_numpy() == "N"].sum()),
        "priority_coverage": float(
            svals[schedule["action"].to_numpy() == "P"].sum() / max(svals.sum(), 1e-15)
        ),
        "targeted_coverage": float(
            svals[schedule["action"].to_numpy() == "B"].sum() / max(svals.sum(), 1e-15)
        ),
        "nominal_implementation_rate": float(np.mean(actions == nominal)),
        "priority_count": int((schedule["action"] == "P").sum()),
        "targeted_count": int((schedule["action"] == "B").sum()),
        "standard_count": int((schedule["action"] == "N").sum()),
        "max_completion_slot": float(completion.max(initial=0.0)),
        "earliest_completion_slot": float(completion[completion > 0].min())
        if np.any(completion > 0)
        else 0.0,
        "mean_utilization": float(utilization["utilization"].mean()),
        "max_utilization": float(utilization["utilization"].max()),
        "workload_variation": float(utilization["used_slots"].std(ddof=0)),
    }
    solver = {
        "solver": "SciPy scipy.optimize.milp (HiGHS)",
        "success": True,
        "stages": solve_records,
        "variables": nvar,
        "binary_variables": int(np.sum(np.asarray(integrality) == 1)),
        "constraints": int(matrix.shape[0]),
        "total_runtime_seconds": float(sum(float(r["runtime_seconds"]) for r in solve_records)),
        "final_mip_gap": solve_records[-1]["mip_gap"],
        "regret_tolerance": regret_tolerance,
    }
    return ScheduleResult(True, schedule, utilization, metrics, solver)


def greedy_schedule(
    vessels: pd.DataFrame,
    inspectors: pd.DataFrame,
    desired_actions: Sequence[str],
    action_regrets: np.ndarray,
    priorities: Sequence[float],
    *,
    binary: bool = False,
    supports: Sequence[float] | None = None,
    decision_risks: np.ndarray | None = None,
) -> ScheduleResult:
    """Transparent classification-then-scheduling baseline with downgrade repair."""

    desired = np.asarray(desired_actions, dtype=object)
    qvals = np.asarray(priorities, dtype=float)
    svals = qvals if supports is None else np.asarray(supports, dtype=float)
    risks = action_regrets if decision_risks is None else np.asarray(decision_risks, dtype=float)
    order = sorted(
        range(len(vessels)),
        key=lambda i: (
            0 if bool(vessels.iloc[i].get("mandatory", False)) else 1,
            0 if desired[i] == "P" else 1,
            int(vessels.iloc[i]["latest_slot"]),
            -qvals[i],
        ),
    )
    occupancy: dict[str, set] = {row.inspector_id: set() for row in inspectors.itertuples()}
    workload: dict[str, int] = {row.inspector_id: 0 for row in inspectors.itertuples()}
    rows: dict[int, dict[str, object]] = {}

    def place(i: int, action: str) -> tuple[str, int, int] | None:
        vessel = vessels.iloc[i]
        duration = int(vessel[f"duration_{action}"])
        candidates = []
        for inspector in inspectors.itertuples():
            if not _qualified(str(vessel[f"requirement_{action}"]), inspector.qualifications):
                continue
            if workload[inspector.inspector_id] + duration > int(inspector.max_work_slots):
                continue
            first = max(int(vessel.earliest_slot), int(inspector.availability_start))
            last = min(int(vessel.latest_slot), int(inspector.availability_end)) - duration
            for start in range(first, last + 1):
                task_slots = set(range(start, start + duration))
                if not task_slots & occupancy[inspector.inspector_id]:
                    candidates.append(
                        (
                            start + duration,
                            start,
                            workload[inspector.inspector_id],
                            inspector.inspector_id,
                        )
                    )
                    break
        if not candidates:
            return None
        completion, start, _used, inspector_id = min(candidates)
        occupancy[inspector_id].update(range(start, completion))
        workload[inspector_id] += duration
        return inspector_id, start, completion

    for i in order:
        vessel = vessels.iloc[i]
        requested = "P" if bool(vessel.get("mandatory", False)) else str(desired[i])
        if requested == "N":
            options = ["N"]
        elif requested == "B":
            options = ["B", "N"]
        elif binary:
            options = ["P", "N"]
        else:
            options = ["P", "B", "N"]
        placed = None
        final_action = "N"
        for action in options:
            if action == "N":
                final_action = "N"
                break
            candidate = place(i, action)
            if candidate is not None:
                final_action = action
                placed = candidate
                break
        if bool(vessel.get("mandatory", False)) and final_action != "P":
            return ScheduleResult(
                False, pd.DataFrame(), pd.DataFrame(), {}, {"solver": "greedy", "success": False}
            )
        rows[i] = {
            "vessel_id": vessel["vessel_id"],
            "action": final_action,
            "inspector": "" if placed is None else placed[0],
            "start_slot": np.nan if placed is None else placed[1],
            "completion_slot": np.nan if placed is None else placed[2],
            "duration_slots": 0 if placed is None else placed[2] - placed[1],
            "mandatory": bool(vessel.get("mandatory", False)),
        }
    schedule = pd.DataFrame([rows[i] for i in range(len(vessels))])
    util_rows = []
    for inspector in inspectors.itertuples():
        used = workload[inspector.inspector_id]
        util_rows.append(
            {
                "inspector_id": inspector.inspector_id,
                "assigned_tasks": int((schedule["inspector"] == inspector.inspector_id).sum()),
                "used_slots": used,
                "regular_work_slots": int(inspector.regular_work_slots),
                "max_work_slots": int(inspector.max_work_slots),
                "overtime_slots": max(0, used - int(inspector.regular_work_slots)),
                "utilization": used / float(inspector.max_work_slots),
            }
        )
    utilization = pd.DataFrame(util_rows)
    action_idx = schedule["action"].map(ACTION_INDEX).to_numpy()
    completion = schedule["completion_slot"].fillna(0).to_numpy(float)
    nominal = np.argmin(action_regrets, axis=1)
    metrics = {
        "total_regret": float(action_regrets[np.arange(len(vessels)), action_idx].sum()),
        "total_overtime_slots": float(utilization["overtime_slots"].sum()),
        "total_decision_risk": float(risks[np.arange(len(vessels)), action_idx].sum()),
        "risk_weighted_completion": float(qvals @ completion),
        "normalized_risk_weighted_completion": float(
            qvals @ completion / max(qvals[schedule["action"].to_numpy() != "N"].sum(), 1e-15)
        ),
        "missed_risk_exposure": float(svals[schedule["action"].to_numpy() == "N"].sum()),
        "priority_coverage": float(
            svals[schedule["action"].to_numpy() == "P"].sum() / max(svals.sum(), 1e-15)
        ),
        "targeted_coverage": float(
            svals[schedule["action"].to_numpy() == "B"].sum() / max(svals.sum(), 1e-15)
        ),
        "nominal_implementation_rate": float(np.mean(action_idx == nominal)),
        "priority_count": int((schedule["action"] == "P").sum()),
        "targeted_count": int((schedule["action"] == "B").sum()),
        "standard_count": int((schedule["action"] == "N").sum()),
        "max_completion_slot": float(completion.max(initial=0.0)),
        "earliest_completion_slot": float(completion[completion > 0].min())
        if np.any(completion > 0)
        else 0.0,
        "mean_utilization": float(utilization["utilization"].mean()),
        "max_utilization": float(utilization["utilization"].max()),
        "workload_variation": float(utilization["used_slots"].std(ddof=0)),
    }
    return ScheduleResult(
        True,
        schedule,
        utilization,
        metrics,
        {
            "solver": "deterministic earliest-feasible greedy repair",
            "success": True,
            "total_runtime_seconds": 0.0,
        },
    )


def verify_schedule(
    vessels: pd.DataFrame, inspectors: pd.DataFrame, schedule: pd.DataFrame
) -> dict[str, bool]:
    """Independent schedule checks used by tests and the output audit."""

    vessel_map = vessels.set_index("vessel_id")
    inspector_map = inspectors.set_index("inspector_id")
    checks = {
        "action_exclusivity": len(schedule) == len(vessels)
        and schedule["vessel_id"].nunique() == len(vessels),
        "time_windows": True,
        "compatibility": True,
        "inspector_nonoverlap": True,
        "work_limits": True,
        "mandatory_inspections": True,
    }
    occupied: dict[str, set] = {idx: set() for idx in inspector_map.index}
    used: dict[str, int] = {idx: 0 for idx in inspector_map.index}
    for row in schedule.itertuples():
        vessel = vessel_map.loc[row.vessel_id]
        if bool(vessel["mandatory"]) and row.action != "P":
            checks["mandatory_inspections"] = False
        if row.action == "N":
            continue
        inspector = inspector_map.loc[row.inspector]
        duration = int(vessel[f"duration_{row.action}"])
        if not (
            int(vessel["earliest_slot"]) <= int(row.start_slot)
            and int(row.completion_slot) <= int(vessel["latest_slot"])
            and int(row.completion_slot) - int(row.start_slot) == duration
            and int(inspector["availability_start"]) <= int(row.start_slot)
            and int(row.completion_slot) <= int(inspector["availability_end"])
        ):
            checks["time_windows"] = False
        if not _qualified(str(vessel[f"requirement_{row.action}"]), inspector["qualifications"]):
            checks["compatibility"] = False
        slots = set(range(int(row.start_slot), int(row.completion_slot)))
        if slots & occupied[row.inspector]:
            checks["inspector_nonoverlap"] = False
        occupied[row.inspector].update(slots)
        used[row.inspector] += duration
    for inspector_id, workload in used.items():
        if workload > int(inspector_map.loc[inspector_id, "max_work_slots"]):
            checks["work_limits"] = False
    return checks
