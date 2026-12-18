"""Run the fixed numerical case or a selected experiment."""

import argparse
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        default="case",
        choices=["case", "comparisons", "sensitivity", "timing", "robustness", "uscg"],
    )
    parser.add_argument(
        "--quick", action="store_true", help="Smoke test with a subset of settings or replications"
    )
    args = parser.parse_args()
    if args.quick and args.task not in {"timing", "robustness", "uscg"}:
        parser.error("--quick applies to timing, robustness or uscg")
    import case as fixed

    if args.quick:
        fixed.RESULTS_DIR = fixed.RESULTS_DIR / "quick"
    case = fixed.load_case()
    base = fixed.run_baseline(case)
    fixed.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tables = fixed.baseline_tables(case, base)
    fixed.save_baseline_outputs(case, base, tables)
    print(
        "Baseline objectives",
        [round(s["objective"], 6) for s in base["schedule_result"].solver["stages"]],
        flush=True,
    )
    if args.task == "timing":
        import timing

        timing.run(case, base, args.quick)
    elif args.task == "robustness":
        import robustness

        robustness.run(case, base, 3 if args.quick else 500)
    elif args.task == "uscg":
        import uscg

        uscg.run(base, args.quick)
    elif args.task in {"comparisons", "sensitivity"}:
        import experiments

        experiments.run(case, base, args.task)
    print("Results written to", fixed.RESULTS_DIR.relative_to(fixed.ROOT))


if __name__ == "__main__":
    main()
