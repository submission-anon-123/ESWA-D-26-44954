"""Draw the framework and the available full-run figures as EPS files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = R / "figures"
BLUE, PURPLE = "#0072BD", "#7E2F8E"
COLORS = dict(P="#D95319", B="#EDB120", N="#B8B8B8")
LABELS = dict(P="Priority inspection", B="Targeted verification", N="Standard processing")
plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "legend.framealpha": 1,
                     "lines.markersize": 4, "lines.linewidth": 1.3, "ps.fonttype": 42})


def read(name):
    return pd.read_csv(R / (name + ".csv"))


def labels(ids):
    return [f"${key[0]}_{{{int(key[1:])}}}$" for key in ids]


def save(fig, name, panels=()):
    for ax, letter in zip(panels, "abc"):
        ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=9)
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.savefig(OUT / (name + ".eps"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(name)


def framework():
    steps = [
        ("Stage I: Probabilistic\nlinguistic vessel assessment",
         ["Collect and validate expert\nand operational information",
          "Measure agreement and\naggregate the expert judgments",
          "Determine criterion weights\nwith PL-BWM",
          "Calculate inspection support\nand compromise priority"]),
        ("Stage II: Three-way\ninspection decisions",
         ["Construct common\naction losses and generalized\ndecision risks",
          "Derive decision\nthresholds and verify the loss\nconditions",
          "Determine nominal actions\nand action regrets"]),
        ("Stage III: Capacity-\nconstrained inspection planning",
         ["Construct feasible\nassignments and execution\nintervals",
          "Define the action-\nregret, overtime, and\ncompletion objectives",
          "Solve the objectives\nin priority order and determine\nthe final plan"]),
    ]
    fig, ax = plt.subplots(figsize=(9.4, 5))
    ax.set(xlim=(0, 3), ylim=(0, 1))
    ax.axis("off")
    number = 0
    for col, (title, items) in enumerate(steps):
        x = col + 0.5
        ax.add_patch(Rectangle((x-.46, .01), .92, .98, ls="--", fill=False, ec=".4"))
        ax.text(x, .91, title, ha="center", va="center", weight="bold")
        if col:
            ax.annotate("", (x-.46, .5), (x-.54, .5), arrowprops=dict(arrowstyle="->"))
        prev = None
        for y, item in zip(np.linspace(.745, .12, len(items)), items):
            number += 1
            ax.add_patch(Rectangle((x-.43, y-.082), .86, .164, fill=False, ec=".6"))
            ax.text(x, y, f"Step {number}: {item}", ha="center", va="center", fontsize=7.1)
            if prev is not None:
                ax.annotate("", (x, y+.082), (x, prev-.082),
                            arrowprops=dict(arrowstyle="->", shrinkA=0, shrinkB=0))
            prev = y
    save(fig, "fig1")


def assessment():
    e = read("expert_weights")
    ids = labels(e.expert_id)
    x = np.arange(len(e))
    fig, axs = plt.subplots(1, 3, figsize=(8, 2.55), layout="constrained",
                            gridspec_kw={"width_ratios": [1.3, 1, 1]})
    sim = read("expert_pairwise_similarity").set_index("expert_id")
    im = axs[0].imshow(sim, cmap="Blues", vmin=.8, vmax=1)
    axs[0].set_yticks(x, ids)
    fig.colorbar(im, ax=axs[0], fraction=.05)
    axs[1].bar(x, e.consensus_degree, color=BLUE)
    axs[1].set(ylabel="Consensus degree", ylim=(0, 1))
    axs[2].bar(x, e.expert_weight, color=PURPLE)
    axs[2].set(ylabel="Expert weight", ylim=(0, .145))
    axs[2].axhline(1/len(e), color=".3", ls="--", lw=.8)
    for ax in axs:
        ax.set_xticks(x, ids, rotation=45)
    save(fig, "consensus_heatmap", axs)

    c = read("criteria_weights")
    fig, ax = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    lines = ax.plot(labels(c.criterion), read("bwm_individual_weights")[c.criterion].T.to_numpy(),
                    color=".65", ls="--", lw=.8)
    lines[0].set_label("Individual experts")
    ax.plot(labels(c.criterion), c.group_weight, "o-", color=BLUE, mfc="white",
            label="Consensus-weighted group")
    ax.set(xlabel="Assessment criterion", ylabel="Criterion weight", ylim=(.07, .24))
    ax.legend(ncol=2, loc="upper left")
    save(fig, "criterion_weights")

    v = read("vessel_indices_actions").sort_values("vikor_rank")
    x = np.arange(len(v))
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 3.8), sharex=True,
                               height_ratios=[2.3, 1], layout="constrained")
    for k, name, style, color in [
        ("S", "Aggregate inspection support", "o-", BLUE),
        ("R", "Maximum criterion risk", "s--", COLORS["B"]),
        ("Q", "Compromise inspection priority", "^-.", PURPLE),
    ]:
        a.plot(x, v[k], style, color=color, mfc="white", label=name)
    a.set(ylabel="Assessment index", ylim=(-.03, 1.08))
    a.legend(loc="lower left")
    y = {"N": 0, "B": 1, "P": 2}
    for j, row in enumerate(v.itertuples()):
        actions = [row.nominal_action, row.optimized_action]
        b.plot([j-.1, j+.1], [y[t] for t in actions], color=".35", lw=.8)
        for pos, t, symbol in zip([j-.1, j+.1], actions, "os"):
            b.plot(pos, y[t], symbol, color=COLORS[t])
    for symbol, name in zip("os", ["Nominal inspection action", "Optimized inspection action"]):
        b.plot([], [], symbol, color=".35", label=name)
    b.set_xticks(x, labels(v.vessel_id), rotation=45)
    b.set_yticks([0, 1, 2], ["Standard", "Targeted", "Priority"])
    b.set(ylim=(-.4, 2.4), xlabel="Vessel ordered by baseline $Q_i$")
    b.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, "vessel_risk_indices")


def schedule():
    fig, ax = plt.subplots(figsize=(7.3, 2.8), layout="constrained")
    for a in read("schedule").itertuples():
        if a.action == "N":
            continue
        i = int(a.inspector[1:])
        ax.barh(i, a.duration_hours, left=a.start_hour, height=.55, edgecolor=".25",
                color=COLORS[a.action], hatch="//" if a.action == "P" else "")
        ax.text((a.start_hour+a.completion_hour)/2, i, labels([a.vessel_id])[0],
                va="center", ha="center")
    ax.set_yticks(range(1, 6), labels([f"I{i}" for i in range(1, 6)]))
    ax.set(xticks=range(13), xlim=(0, 12), ylim=(5.5, .5), xlabel="Planning time (h)", ylabel="Inspector")
    ax.grid(axis="x", ls=":", color=".85")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=COLORS[t], edgecolor=".25",
                                 label=LABELS[t], hatch="//" if t == "P" else "") for t in "PB"],
              ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, "gantt_schedule")



def dispersion():
    d = read("dispersion")
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 1.95), layout="constrained")
    for ax, (_, g) in zip(axs, d.groupby("boundary", sort=False)):
        t = g.threshold.iloc[0]
        ax.axvline(t, color=".35", ls="--", lw=1)
        for y, a in zip([2, 1, 0], g.iloc[[0, 2, 3]].itertuples()):
            ax.plot(a.support, y, "D" if y == 0 else "o", mfc="white",
                    color=PURPLE if y == 0 else BLUE)
            right = a.support > t
            ax.annotate(f"{a.support:.4f}  {a.action}", (a.support, y),
                        xytext=(5 if right else -5, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center")
        ax.set_yticks([2, 1, 0], ["$W_1$  Both", "$W_2$  Point", "$W_2$  Spread"])
        ax.xaxis.set_major_formatter("{x:.4f}")
        ax.set(xticks=t+np.array([-.004, 0, .004]), xlim=(t-.0077, t+.0077),
               ylim=(-.6, 2.6), xlabel="Inspection support")
        ax.grid(axis="y", ls=":", color=".85")
    save(fig, "dispersion", axs)


def stacked(ax, x, counts, short=False):
    bottom = np.zeros(len(x))
    for t, hatch in zip("PBN", ["//", "", ".."]):
        values = counts[t].to_numpy()
        ax.bar(x, values, bottom=bottom, width=.65, hatch=hatch, color=COLORS[t],
               edgecolor=".25", lw=.6, label=LABELS[t].split()[0] if short else LABELS[t])
        bottom += values


def sensitivity():
    c = read("capacity")
    x = c.inspector_count
    fig = plt.figure(figsize=(7.6, 3), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    a, b, d = [fig.add_subplot(pos) for pos in (grid[0, 0], grid[1, 0], grid[:, 1])]
    a.plot(x, c.total_regret, "o-", color=BLUE, mfc="white")
    a.set(ylabel="Total action regret", xticks=x, xticklabels=[])
    b.plot(x, 100*c.nominal_implementation_rate, "s--", color=PURPLE, mfc="white")
    b.set(ylabel="Nominal actions (%)", xticks=x, xlabel="Available inspectors")
    stacked(d, x, dict(P=c.priority_count, B=c.targeted_count, N=c.standard_count), True)
    d.set(xlabel="Available inspectors", ylabel="Number of vessels", xticks=x, ylim=(0, 18))
    d.legend(ncol=3, loc="upper center", columnspacing=.8)
    save(fig, "capacity_sensitivity", [a, d])

    z = read("near_optimal")
    f = read("overtime_frontier").set_index("cap").loc[1]
    t = f.regret_increase_pct
    top = z.total_overtime_slots.iloc[0]
    fig, ax = plt.subplots(figsize=(6, 2.1), layout="constrained")
    ax.step([0, t, 100], [top, f.total_overtime_slots, f.total_overtime_slots],
            where="post", color=BLUE)
    ax.plot(100*z.regret_tolerance, z.total_overtime_slots, "o", color=BLUE, mfc="white")
    ax.plot(t, f.total_overtime_slots, "o", color=PURPLE)
    ax.text(20, top+.12, f"TAR = {z.total_regret.iloc[0]:.4f}", color=BLUE)
    ax.text(t+5, f.total_overtime_slots+.12, f"TAR = {f.total_regret:.4f}", color=PURPLE)
    vessel, change = f.changes.split(": ")
    ax.annotate(labels([vessel])[0]+" shifts from "+change, (t, 1.5), xytext=(t-38, 1.5),
                va="center", arrowprops=dict(arrowstyle="->"))
    ax.set_xticks([0, 20, 40, 60, t, 80, 100], ["0", "20", "40", "60", f"{t:.1f}", "80", "100"])
    ax.set(xlabel="Permitted increase in minimum TAR (%)", ylabel="Overtime (slots)",
           yticks=[1, 2], xlim=(-2, 103), ylim=(.7, 2.35))
    ax.grid(axis="y", ls=":", color=".8")
    save(fig, "overtime_step")


def frequencies():
    ids = read("vessel_indices_actions").sort_values("vikor_rank").vessel_id
    data = read("action_frequencies").set_index("vessel_id").loc[ids]
    fig, ax = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
    x = np.arange(len(ids))
    stacked(ax, x, data.reindex(columns=list("PBN"), fill_value=0))
    ax.set_xticks(x, labels(ids), rotation=45)
    ax.set(xlabel="Vessel ordered by baseline $Q_i$", ylabel="Conditional action frequency",
           ylim=(0, 1), xlim=(-1, len(x)))
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, "action_acceptability")


def timing(local):
    if local:
        data = read("figure10")
    else:
        data = pd.read_csv(ROOT / "data/published_timings.csv")
        data = data.query("setting == 'reference' and builder == 'indexed' and vessels <= 45")
    x = np.arange(len(data))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), layout="constrained")
    bars = a.bar(x, data.build_s, width=.55, color=BLUE)
    a.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    a.set(ylabel="Construction time (s)", ylim=(0, data.build_s.max()*1.15))
    b.plot(x, data.solve_s, "o-", color=PURPLE, mfc="white")
    b.set(ylabel="Solver time (s)", ylim=(0, data.solve_s.max()*1.2))
    for j, row in enumerate(data.itertuples()):
        if row.status == "Time limit":
            b.annotate(f"Stage {row.stage} limit", (j, row.solve_s), ha="center",
                       xytext=(0, 6), textcoords="offset points", fontsize=7)
    for ax in (a, b):
        ax.set_xticks(x, data.vessels)
        ax.set(xlabel="Number of vessels", xlim=(-.5, len(x)-.5))
    save(fig, "scalability_performance", [a, b])


def uscg():
    prefix = "uscg/equal_overtime/"
    data = read(prefix+"matched_summary").set_index("comparator").loc[
        ["Binary", "Classification repair", "Regret sequential repair",
         "Minimum change", "Minimum change then regret"]
    ]
    curve = read(prefix+"regret_allowance_summary")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 2.85), width_ratios=[1.45, 1],
                               layout="constrained")
    x = np.arange(len(data))
    a.bar(x-.18, data.reference_tar, width=.36, color=BLUE, ec=".2", label="Reference")
    a.bar(x+.18, data.integrated_tar, width=.36, color=COLORS["B"], ec=".2",
          hatch="//", label="Integrated")
    a.set_xticks(x, ["Binary", "Greedy\nrepair", "Regret-guided\nrepair",
                     "Minimum\nchange", "Minimum\nchange +\nregret"], fontsize=7)
    a.set(ylabel="Mean total action regret", ylim=(0, 1.2))
    a.legend(ncol=2, loc="upper center")
    b.plot(100*curve.theta, curve.ot, "o-", color=PURPLE, mfc="white")
    b.set(xlabel="Regret allowance (%)", ylabel="Mean overtime (slots)",
          xticks=[0, 5, 10, 20, 30, 40, 50], ylim=(4.2, 6))
    for ax in (a, b):
        ax.grid(axis="y", color=".85", ls=":")
    save(fig, "uscg_equal_overtime", [a, b])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-timing", action="store_true",
                        help="Use results/figure10.csv instead of the original timing records")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    framework()
    for name, task, draw in [
        ("schedule", "case", assessment), ("schedule", "case", schedule),
        ("dispersion", "comparisons", dispersion), ("near_optimal", "sensitivity", sensitivity),
        ("action_frequencies", "robustness", frequencies),
        ("uscg/equal_overtime/matched_summary", "uscg", uscg),
    ]:
        if (R / (name + ".csv")).is_file():
            draw()
        else:
            print(f"Skipped {draw.__name__}. Run python run.py {task} first.")
    timing(args.local_timing)
