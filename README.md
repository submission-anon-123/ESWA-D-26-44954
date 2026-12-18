# Capacity-constrained vessel inspection planning

Run the commands below from the extracted directory. The numerical case uses fixed input tables and runs offline after installation. The tested interpreter is Python 3.13.5. SciPy supplies the HiGHS solver.

```sh
python -m pip install -r requirements.txt
python run.py
```

## Original case

The constructed case covers 15 vessels, eight criteria, eight synthetic assessment profiles and 24 half-hour slots. The program reads the following files in `data/` directly. No random seed or input generator is used for this case.

| File | Contents |
| --- | --- |
| `vessels.csv` | Time windows, task durations, qualifications and mandatory inspections |
| `inspectors.csv` | Availability, qualifications and work limits for I1 to I5, plus I6 and I7 for staffing sensitivity |
| `criteria.csv` | Criterion definitions and direction |
| `expert_assessments.csv` | 960 profile–vessel–criterion distributions over terms 0 through 6 |
| `bwm_comparisons.csv` | 128 best-to-other and other-to-worst distributions over ratios 1 through 9 |
| `loss_assessments.csv` | 32 profile-specific loss distributions over terms 0 through 6 |

Each `p` column gives the probability of the indicated term or ratio. The program computes the expert and criterion weights, risk support, action losses, thresholds, nominal decisions and schedule. It checks each schedule against the vessel and inspector constraints.

For a reference check, `results/schedule.csv` should contain two priority inspections (P), ten targeted verifications (B) and three standard processing decisions (N). V06 and V11 change from P to B. The three successive objectives in `results/solver_metadata.json` are total action regret 0.111576, two overtime slots and risk-weighted completion 62.186107. Equivalent optimal schedules may differ in assignment or start time.

## Additional experiments

Each command also runs the original case. Full results go to `results/`. Adding `--quick` to the timing, robustness or USCG command writes a reduced test to `results/quick/`. Repeating a command replaces its corresponding files.

| Command | Analysis and selected outputs |
| --- | --- |
| `python run.py comparisons` | Weighting formulations, assessment and planning benchmarks, and ablations in `bwm_forms.csv`, `assessment_summary.csv`, `planning.csv` and `ablation.csv` |
| `python run.py sensitivity` | Parameter, expert, candidate-set and resource changes, including `capacity.csv` and `overtime_frontier.csv` |
| `python run.py timing` | 23 distinct settings for Table 22 and Figure 10 in `timings.csv`, `timing_stages.json` and `figure10.csv` |
| `python run.py robustness` | 500 paired draws in four conditions, including `perturbation_summary.csv`, `paired_tests.csv` and `action_frequencies.csv` |
| `python run.py uscg` | Public-data assessment, planning and matched overtime experiments in `uscg/` and `uscg/equal_overtime/` |

For Table 16, use `reference_total_regret` and `reference_normalized_risk_weighted_completion` in `ablation.csv`. These evaluate every plan with the full method's regrets and priorities. The unprefixed columns retain each variant's own scores.

For Figure 6, `data/dispersion.csv` contains the six reported support values and the central terms for C5. The seven unchanged assessments in each pair are unavailable. The comparisons command uses the reported supports directly, calculates the decisions from the case thresholds and checks the support changes from the C5 distributions within rounding precision. It writes `dispersion.csv` in `results/`.

For Section 5.5, `set_schedules.csv` compares common vessels under fixed and renormalized priorities at v = 0.75 after removing V12 or adding V16. V16 is assumed nonmandatory. It enters normalization, then its strictly preferred standard processing requires no inspector time. The program therefore needs no window or duration for V16. `two_task_orders.csv` evaluates both orders of the one-hour tasks for V06 and V11. For Figure 8, `near_optimal.csv` gives the six tested allowances and `overtime_frontier.csv` identifies the switch and the affected vessel.

Only the timing benchmark reads `data/timing_coefficients.csv`. This file preserves the 15 sets of priority and action-regret coefficients used to build the timed models. The program checks them against the independently calculated case values within 1e-12 before solving. This avoids changes in the solver search caused by floating-point rounding.

The original measurements for Tables 12 and 22 and Figure 10 are in `data/published_timings.csv`. They cover 23 settings, including stage times, objectives and bounds. For Table 12, select 15 vessels, `reference` and `indexed`. The original runs use Windows 11, an Intel Core i7-13700KF, 31.7 GiB of usable RAM, Python 3.13.5, SciPy 1.18.0 and HiGHS 1.12.0.

The timing run uses one solver thread and a 30-second limit per stage. Construction and solver times are recorded separately. A time limit stops the sequence. Times, gaps and the stage reached can vary by machine and workload. The quick run uses the 15- and 30-vessel sizes.

Only perturbations and bootstrap resampling use random draws. Perturbations start from the fixed case and use an eight-second limit per stage. The quick run uses three draws. Quick runs serve only to check execution.

## Figures

After running the relevant experiments, use the following commands to generate EPS files in `results/figures/`.

```sh
python -m pip install matplotlib==3.11.0
python figures.py
```

The script draws Figure 1 directly. The original case supplies Figures 2–5, comparisons supply Figure 6, sensitivity supplies Figures 7–8, robustness supplies Figure 9 and USCG supplies Figure 11. Missing results are skipped. Quick runs are excluded. Figure 10 uses the original measurements by default. To plot new measurements, run `python run.py timing` followed by `python figures.py --local-timing`.

## Optional USCG data

Install the Parquet reader with `python -m pip install pyarrow==26.0.1`. The USCG command downloads three files on first use from the [Webb Institute PSC Inspection Dataset, USCG partition](https://github.com/Webb-Institute/psc-inspection-dataset/tree/3791a9e0371dd4c6c54bf3eca057fa6c78f9d35f/data/output/psc-uscg). For offline use, place `uscg_psc_inspections.parquet`, `deficiencies.parquet` and `operational_controls.parquet` from that revision in `public_data/`. The program verifies their SHA-256 checksums.

`data/cohorts.csv` specifies 64 groups of 12 examination identifiers and their constructed task inputs. Each group is evaluated under three staffing profiles. The quick run uses all assessment records, five vessel bootstrap samples and the first group under all three profiles. The full run uses 500 vessel bootstrap samples and all 192 planning instances. The USCG overtime analysis uses an integer feasibility tolerance of 1e-9 for capped solves to keep overtime bounds consistent with whole slots. It retries failed solves with presolve disabled.
